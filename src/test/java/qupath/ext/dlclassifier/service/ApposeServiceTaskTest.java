package qupath.ext.dlclassifier.service;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import org.apposed.appose.Service;
import org.apposed.appose.Service.Task;
import org.apposed.appose.Service.TaskStatus;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.ext.dlclassifier.model.ChannelConfiguration;
import qupath.ext.dlclassifier.model.InferenceConfig;

/**
 * Drives the DL classifier's own task submission ({@link ApposeService#runTask}
 * and the overlay's single-tile inference) against a real Appose
 * {@link Service} over {@code fake_appose_worker.py}, counting how many times
 * each task is actually sent to Python. Skipped when no {@code python3} is on
 * the PATH.
 */
class ApposeServiceTaskTest {

    private static final Logger logger = LoggerFactory.getLogger(ApposeServiceTaskTest.class);
    private static final String WORKER_RESOURCE = "qupath/ext/dlclassifier/fake_appose_worker.py";

    @TempDir
    Path tmp;

    private Path workerScript;
    private Workers workers;

    /** Fake workers that count replacements and every EXECUTE sent to any of them. */
    private final class Workers implements ApposeTaskRunner.WorkerSource {
        Service current;
        int replacements;
        boolean firstIsStale;
        final AtomicInteger executes = new AtomicInteger();
        final List<Service> spawned = new ArrayList<>();

        @Override
        public Service worker() {
            if (current == null) {
                current = spawn(firstIsStale);
            }
            return current;
        }

        @Override
        public void replaceWorker(Service stale) {
            if (stale != current) {
                return;
            }
            ApposeSupport.stopWorker(current, 1000, logger);
            current = spawn(false);
            replacements++;
        }

        private Service spawn(boolean stale) {
            Service s = stale
                    ? new Service(tmp.toFile(), "python3", "-I", workerScript.toString(), "--stale")
                    : new Service(tmp.toFile(), "python3", "-I", workerScript.toString());
            s.debug(msg -> {
                if (msg != null && msg.contains("\"requestType\":\"EXECUTE\"")) {
                    executes.incrementAndGet();
                }
            });
            spawned.add(s);
            return s;
        }

        void close() {
            for (Service s : spawned) {
                ApposeSupport.stopWorker(s, 1000, logger);
            }
        }
    }

    @BeforeAll
    static void requirePython() {
        boolean available = false;
        try {
            Process p = new ProcessBuilder("python3", "--version")
                    .redirectErrorStream(true)
                    .start();
            available = p.waitFor() == 0;
        } catch (IOException | InterruptedException e) {
            // not available
        }
        assumeTrue(available, "python3 is not on the PATH; skipping the fake-worker tests");
    }

    @BeforeEach
    void extractWorker() throws IOException {
        workerScript = tmp.resolve("fake_appose_worker.py");
        try (InputStream is = getClass().getClassLoader().getResourceAsStream(WORKER_RESOURCE)) {
            if (is == null) {
                throw new IOException("Missing test resource " + WORKER_RESOURCE);
            }
            Files.copy(is, workerScript, StandardCopyOption.REPLACE_EXISTING);
        }
        workers = new Workers();
    }

    @AfterEach
    void stopWorkers() {
        workers.close();
    }

    /** A service whose every script is the fake worker's {@code mode}. */
    private ApposeService serviceRunning(String mode) {
        return new ApposeService(workers, name -> "#fake: " + mode + "\n");
    }

    @Test
    void anOverlayTileThatDiesPartWayIsNotSentAgain() {
        // inference_pixel.py never calls task.update, so a tile whose Python
        // dies part-way reports nothing before the "thread death".
        ApposeService service = serviceRunning("silent-then-die");
        ChannelConfiguration channels = ChannelConfiguration.builder()
                .selectedChannels(List.of(0))
                .channelNames(List.of("Gray"))
                .bitDepth(8)
                .build();
        InferenceConfig config =
                InferenceConfig.builder().tileSize(64).overlap(0).build();
        byte[] tile = new byte[8 * 8];

        assertThrows(
                IOException.class,
                () -> new ApposeClassifierBackend()
                        .runSingleTilePixelInference(
                                service, "model", tile, "t0", 8, 8, 1, "uint8", channels, config, 0));

        assertEquals(1, workers.executes.get(), "the tile was sent to Python more than once");
        assertEquals(0, workers.replacements);
    }

    @Test
    void aTaskOnAStaleWorkerRunsOnceOnAFreshWorker() throws IOException {
        workers.firstIsStale = true;
        ApposeService service = serviceRunning("die-first");

        Task task = service.runTask("health_check", Map.of());

        assertEquals(TaskStatus.COMPLETE, task.status);
        assertEquals(1, workers.replacements, "the stale worker was not replaced before the retry");
        assertEquals(2, workers.executes.get());
    }

    @Test
    void aTaskThatReportedProgressIsNotRetried() {
        ApposeService service = serviceRunning("update-then-die");

        IOException e = assertThrows(IOException.class, () -> service.runTask("train", Map.of()));

        assertTrue(e.getMessage().contains("thread death"), e.getMessage());
        assertEquals(1, workers.executes.get());
        assertEquals(0, workers.replacements);
    }

    @Test
    void aStaleWorkerIsNotReplacedWhileAnotherTaskIsUsingIt() throws IOException {
        workers.firstIsStale = true;
        ApposeService service = serviceRunning("die-first");
        IOException[] inner = new IOException[1];

        // The outer task is submitted (counted in flight) but not yet started
        // when the inner one meets the stale worker; replacing the worker then
        // would end the outer task, so the inner failure is reported instead.
        Task outer = service.runTask("outer", Map.of(), new ApposeTaskRunner.Options().onCreated(t -> {
                    try {
                        service.runTask("inner", Map.of());
                    } catch (IOException e) {
                        inner[0] = e;
                    }
                }));

        assertEquals(TaskStatus.COMPLETE, outer.status);
        assertTrue(inner[0] != null && inner[0].getMessage().contains("still running"), String.valueOf(inner[0]));
        assertEquals(0, workers.replacements);
    }
}

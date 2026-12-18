package qupath.ext.dlclassifier.service;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import qupath.ext.dlclassifier.controller.TrainingWorkflow;
import qupath.ext.dlclassifier.model.ClassifierMetadata;
import qupath.ext.dlclassifier.scripting.DLClassifierScripts;

/** Images read from the project for a job are closed when the job is done with them. */
class OpenedImagesTest {

    @Test
    @DisplayName("every server read from the project is closed with the object")
    void everyServerReadFromTheProjectIsClosed() throws Exception {
        var a = FakeEntries.entry("a", 64, 32, false);
        try (OpenedImages opened = new OpenedImages()) {
            opened.openOrRead(null, a.entry());
            assertFalse(a.opened().get(0).isClosed());
        }
        assertTrue(a.allClosed());
    }

    @Test
    @DisplayName("a project batch closes the images it skips")
    void batchClassificationClosesSkippedImages() {
        var a = FakeEntries.entry("a", 64, 32, false);
        var b = FakeEntries.entry("b", 64, 32, false);
        ClassifierMetadata classifier = ClassifierMetadata.builder()
                .id("m")
                .name("m")
                .addClass(0, "Tumor", "#ff0000")
                .build();
        var result = DLClassifierScripts.classifyProjectImages(
                classifier, List.of(a.entry(), b.entry()), "measurements", true, null);
        assertEquals(2, result.skipped());
        assertTrue(a.allClosed(), "image a was left open");
        assertTrue(b.allClosed(), "image b was left open");
    }

    @Test
    @DisplayName("the whole-image size scan closes an image it could not measure")
    void dimensionScanClosesOnFailure() {
        var ok = FakeEntries.entry("ok", 640, 320, false);
        var bad = FakeEntries.entry("bad", 9000, 9000, true);
        int[] max = TrainingWorkflow.maxDimensions(List.of(ok.entry(), bad.entry()));
        assertArrayEquals(new int[] {640, 320}, max);
        assertTrue(ok.allClosed());
        assertTrue(bad.allClosed(), "the unreadable image was left open");
    }
}

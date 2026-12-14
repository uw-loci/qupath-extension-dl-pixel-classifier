package qupath.ext.dlclassifier.controller;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;

import java.awt.image.BufferedImage;
import java.time.Duration;
import java.util.List;
import java.util.concurrent.Future;
import org.junit.jupiter.api.Test;
import qupath.ext.dlclassifier.model.InferenceConfig;
import qupath.ext.dlclassifier.utilities.TileProcessor;
import qupath.lib.images.servers.ImageServer;
import qupath.lib.images.servers.WrappedBufferedImageServer;

class InferenceBatchPreparerTest {

    private static final int TILE = 64;

    @Test
    void lookAheadBatchCompletesWithOneTileThread() throws Exception {
        ImageServer<BufferedImage> server =
                new WrappedBufferedImageServer("test", new BufferedImage(256, 256, BufferedImage.TYPE_INT_RGB));
        TileProcessor tileProcessor = new TileProcessor(TILE, 0, InferenceConfig.BlendMode.NONE, 4, 1.0);
        List<TileProcessor.TileSpec> tiles = tileProcessor.generateTiles(0, 0, 256, 256, server);
        List<TileProcessor.TileSpec> nextBatch = tiles.subList(4, 8);

        try (InferenceWorkflow.BatchPreparer preparer = new InferenceWorkflow.BatchPreparer(1)) {
            Future<InferenceWorkflow.PreparedBatch> ahead =
                    preparer.prepareAhead(nextBatch, tileProcessor, server, 1, null);
            InferenceWorkflow.PreparedBatch batch = assertTimeoutPreemptively(
                    Duration.ofSeconds(20), () -> ahead.get(), "look-ahead batch never completed");
            assertEquals(4, batch.tileIds().size());
        }
    }
}

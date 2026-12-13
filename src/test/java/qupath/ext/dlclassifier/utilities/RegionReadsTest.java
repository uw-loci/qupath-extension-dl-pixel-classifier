package qupath.ext.dlclassifier.utilities;

import static org.assertj.core.api.Assertions.assertThat;

import java.awt.image.BufferedImage;
import java.awt.image.Raster;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.Stream;
import javax.imageio.ImageIO;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import qupath.ext.dlclassifier.model.ChannelConfiguration;
import qupath.ext.dlclassifier.model.InferenceConfig;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.ImageServer;
import qupath.lib.images.servers.WrappedBufferedImageServer;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.regions.ImagePlane;
import qupath.lib.regions.RegionRequest;
import qupath.lib.roi.ROIs;

/**
 * Reads that extend past the image edge come back zero-padded to the requested size,
 * both through the helper and through the training and tiling call sites that use it.
 */
class RegionReadsTest {

    private static final int W = 70;
    private static final int H = 50;

    @TempDir
    Path dir;

    /** A gray image whose every pixel is nonzero: value = 1 + (x + 3 * y) % 250. */
    private static BufferedImage source() {
        BufferedImage img = new BufferedImage(W, H, BufferedImage.TYPE_BYTE_GRAY);
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                img.getRaster().setSample(x, y, 0, expected(x, y));
            }
        }
        return img;
    }

    private static int expected(int x, int y) {
        return 1 + (x + 3 * y) % 250;
    }

    private static ImageServer<BufferedImage> server() {
        return new WrappedBufferedImageServer("small", source());
    }

    private static RegionRequest request(ImageServer<BufferedImage> server, double ds, int x, int y, int w, int h) {
        return RegionRequest.createInstance(server.getPath(), ds, x, y, w, h, 0, 0);
    }

    /** Asserts that pixel (x, y) of a full-resolution read starting at (x0, y0) matches the source or is 0. */
    private static void assertPaddedRead(Raster r, int x0, int y0) {
        for (int y = 0; y < r.getHeight(); y++) {
            for (int x = 0; x < r.getWidth(); x++) {
                int sx = x0 + x;
                int sy = y0 + y;
                boolean inside = sx >= 0 && sy >= 0 && sx < W && sy < H;
                int want = inside ? expected(sx, sy) : 0;
                assertThat(r.getSample(x, y, 0))
                        .as("pixel (%d, %d) of a read at (%d, %d)", x, y, x0, y0)
                        .isEqualTo(want);
            }
        }
    }

    @Test
    @DisplayName("An in-bounds request is read unchanged")
    void inBoundsIsUnchanged() throws IOException {
        var server = server();
        var req = request(server, 1.0, 10, 5, 30, 20);
        BufferedImage padded = RegionReads.readRegionPadded(server, req);
        assertThat(padded.getWidth()).isEqualTo(30);
        assertThat(padded.getHeight()).isEqualTo(20);
        assertPaddedRead(padded.getRaster(), 10, 5);
    }

    @Test
    @DisplayName("Overhang on the right and bottom is zero, the rest is the image")
    void rightAndBottomOverhang() throws IOException {
        var server = server();
        BufferedImage img = RegionReads.readRegionPadded(server, request(server, 1.0, 0, 0, 96, 96));
        assertThat(img.getWidth()).isEqualTo(96);
        assertThat(img.getHeight()).isEqualTo(96);
        assertThat(img.getType()).isEqualTo(BufferedImage.TYPE_BYTE_GRAY);
        assertPaddedRead(img.getRaster(), 0, 0);
    }

    @Test
    @DisplayName("Overhang on the left and top is zero, the image lands at the right offset")
    void leftAndTopOverhang() throws IOException {
        var server = server();
        BufferedImage img = RegionReads.readRegionPadded(server, request(server, 1.0, -7, -4, 30, 20));
        assertThat(img.getWidth()).isEqualTo(30);
        assertThat(img.getHeight()).isEqualTo(20);
        assertPaddedRead(img.getRaster(), -7, -4);
    }

    @Test
    @DisplayName("At downsample 2 the output is the request size divided by 2, padded with zeros")
    void downsampledOverhang() throws IOException {
        var server = server();
        BufferedImage img = RegionReads.readRegionPadded(server, request(server, 2.0, 0, 0, 128, 128));
        assertThat(img.getWidth()).isEqualTo(64);
        assertThat(img.getHeight()).isEqualTo(64);
        // The image covers 35 x 25 output pixels; beyond that everything is zero.
        Raster r = img.getRaster();
        assertThat(r.getSample(10, 10, 0)).isNotZero();
        for (int y = 0; y < 64; y++) {
            for (int x = 0; x < 64; x++) {
                if (x >= 35 || y >= 25) {
                    assertThat(r.getSample(x, y, 0)).as("pixel (%d, %d)", x, y).isZero();
                }
            }
        }
    }

    @Test
    @DisplayName("A request entirely outside the image gives an all-zero image of the requested size")
    void entirelyOutside() throws IOException {
        var server = server();
        BufferedImage img = RegionReads.readRegionPadded(server, request(server, 1.0, 200, 10, 16, 12));
        assertThat(img.getWidth()).isEqualTo(16);
        assertThat(img.getHeight()).isEqualTo(12);
        assertPaddedRead(img.getRaster(), 200, 10);
    }

    @Test
    @DisplayName("Whole-image training export of an image smaller than the patch writes a zero-padded patch")
    void wholeImageExportOfASmallImage() throws IOException {
        var server = server();
        ImageData<BufferedImage> imageData = new ImageData<>(server);
        imageData
                .getHierarchy()
                .addObject(PathObjects.createAnnotationObject(
                        ROIs.createRectangleROI(0, 0, W, H, ImagePlane.getDefaultPlane()),
                        PathClass.fromString("Tissue")));
        // Whole-image mode: patch = largest side rounded up to a multiple of 32, no context padding.
        int patch = 96;
        ChannelConfiguration channels = ChannelConfiguration.builder()
                .selectedChannels(List.of(0))
                .channelNames(List.of("Gray"))
                .build();
        var extractor = new AnnotationExtractor(imageData, patch, channels, 5, 1.0, 1, 0);

        var result = extractor.exportTrainingData(dir, List.of("Tissue"), 0.0);

        assertThat(result.totalPatches()).isEqualTo(1);
        Path written;
        try (Stream<Path> files = Files.list(dir.resolve("train/images"))) {
            written = files.findFirst().orElseThrow();
        }
        BufferedImage tile = ImageIO.read(written.toFile());
        assertThat(tile.getWidth()).isEqualTo(patch);
        assertThat(tile.getHeight()).isEqualTo(patch);
        assertPaddedRead(tile.getRaster(), 0, 0);
    }

    @Test
    @DisplayName("Inference tile read on an image smaller than one tile is zero-padded to the tile size")
    void tileReadOnAnImageSmallerThanATile() throws IOException {
        var server = server();
        var processor = new TileProcessor(96, 0, InferenceConfig.BlendMode.LINEAR, 16, 1.0);
        var tiles = processor.generateTiles(0, 0, W, H, server);
        assertThat(tiles).hasSize(1);

        for (var spec : tiles) {
            BufferedImage img = processor.readTile(spec, server);
            assertThat(img.getWidth()).isEqualTo(96);
            assertThat(img.getHeight()).isEqualTo(96);
            assertPaddedRead(img.getRaster(), spec.x(), spec.y());
        }
    }
}

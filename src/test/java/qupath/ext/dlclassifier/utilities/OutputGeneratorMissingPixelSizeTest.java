package qupath.ext.dlclassifier.utilities;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.awt.image.BufferedImage;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import qupath.ext.dlclassifier.model.ClassifierMetadata;
import qupath.ext.dlclassifier.model.InferenceConfig;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.ImageServerMetadata;
import qupath.lib.images.servers.WrappedBufferedImageServer;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjects;
import qupath.lib.regions.ImagePlane;
import qupath.lib.roi.ROIs;

/** An image with no pixel size never has um values computed as if a pixel were 1 um. */
class OutputGeneratorMissingPixelSizeTest {

    private static ImageData<BufferedImage> image(double pixelSizeUm) {
        var server = new WrappedBufferedImageServer("img", new BufferedImage(64, 64, BufferedImage.TYPE_BYTE_GRAY));
        if (pixelSizeUm > 0) {
            server.setMetadata(new ImageServerMetadata.Builder(server.getMetadata())
                    .pixelSizeMicrons(pixelSizeUm, pixelSizeUm)
                    .build());
        }
        return new ImageData<>(server);
    }

    private static ClassifierMetadata metadata() {
        return ClassifierMetadata.builder()
                .id("m")
                .name("m")
                .addClass(0, "Tumor", "#ff0000")
                .addClass(1, "Stroma", "#00ff00")
                .build();
    }

    private static InferenceConfig objects(double minSize, double maxSize, double holeFilling, double smoothing) {
        return InferenceConfig.builder()
                .outputType(InferenceConfig.OutputType.OBJECTS)
                .minObjectSize(minSize)
                .maxObjectSize(maxSize)
                .holeFilling(holeFilling)
                .smoothing(smoothing)
                .build();
    }

    private static PathObject annotation() {
        return PathObjects.createAnnotationObject(ROIs.createRectangleROI(0, 0, 32, 32, ImagePlane.getDefaultPlane()));
    }

    @Test
    @DisplayName("no um^2 area is written for an image with no pixel size")
    void areaInSquareMicronsIsNotWrittenWithoutAPixelSize() {
        PathObject parent = annotation();
        new OutputGenerator(image(0), metadata(), objects(0, 0, 0, 0))
                .addClassPixelMeasurements(parent, new long[] {30, 70}, 2.0);
        var ml = parent.getMeasurementList();
        assertFalse(ml.containsKey("DL: Tumor area (um^2)"), "an area in um^2 needs a pixel size");
        assertEquals(30.0, ml.get("DL: Tumor %"), 1e-9);
        assertEquals(100.0, ml.get("DL: Total pixels"), 1e-9);
    }

    @Test
    @DisplayName("the area is still written when the image has a pixel size")
    void areaIsWrittenWithAPixelSize() {
        PathObject parent = annotation();
        new OutputGenerator(image(0.5), metadata(), objects(0, 0, 0, 0))
                .addClassPixelMeasurements(parent, new long[] {30, 70}, 2.0);
        // 30 counted pixels, each (0.5 um x 2) squared = 1 um^2.
        assertEquals(30.0, parent.getMeasurementList().get("DL: Tumor area (um^2)"), 1e-9);
    }

    @Test
    @DisplayName("object output with a size in um is refused on an image with no pixel size")
    void objectSettingsInMicronsAreRefusedWithoutAPixelSize() {
        var none = image(0).getServer().getPixelCalibration();
        String refusal = OutputGenerator.missingPixelSizeRefusal(none, objects(10, 0, 0, 1));
        assertNotNull(refusal);
        assertTrue(refusal.contains("no pixel size"), refusal);
        assertTrue(refusal.contains("Minimum object size"), refusal);
        assertTrue(refusal.contains("smoothing"), refusal);
        assertFalse(refusal.contains("Hole filling"), refusal);
    }

    @Test
    @DisplayName("nothing is refused when no um setting is in use, or the image has a pixel size")
    void nothingIsRefusedWhenNoMicronSettingApplies() {
        var none = image(0).getServer().getPixelCalibration();
        assertNull(OutputGenerator.missingPixelSizeRefusal(none, objects(0, 0, 0, 0)));
        assertNull(OutputGenerator.missingPixelSizeRefusal(
                image(0.5).getServer().getPixelCalibration(), objects(10, 500, 5, 1)));
        InferenceConfig measurements = objects(10, 0, 0, 1).toBuilder()
                .outputType(InferenceConfig.OutputType.MEASUREMENTS)
                .build();
        assertNull(OutputGenerator.missingPixelSizeRefusal(none, measurements));
    }
}

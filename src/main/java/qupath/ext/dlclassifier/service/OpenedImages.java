package qupath.ext.dlclassifier.service;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.gui.QuPathGUI;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.ImageServer;
import qupath.lib.projects.ProjectImageEntry;

/**
 * Project images read for one job. Closing it closes the server of every image it read from the
 * project; an image that is open in the viewer is handed out as it is and never closed.
 */
public final class OpenedImages implements AutoCloseable {

    private static final Logger logger = LoggerFactory.getLogger(OpenedImages.class);

    private final List<ImageServer<BufferedImage>> servers = new ArrayList<>();

    /**
     * Reads an entry's saved image data.
     *
     * @param entry the project entry
     * @return its image data; the server is closed when this object is
     * @throws IOException if the entry cannot be read
     */
    public ImageData<BufferedImage> read(ProjectImageEntry<BufferedImage> entry) throws IOException {
        ImageData<BufferedImage> data = entry.readImageData();
        if (data != null && data.getServer() != null) {
            servers.add(data.getServer());
        }
        return data;
    }

    /**
     * The viewer's own image data when the entry is the open image, so that unsaved objects are
     * seen and a later save does not drop them; otherwise the entry's saved data.
     *
     * @param gui   the QuPath window, or null
     * @param entry the project entry
     * @return the image data; closed with this object only when it was read from the project
     * @throws IOException if the entry cannot be read
     */
    public ImageData<BufferedImage> openOrRead(QuPathGUI gui, ProjectImageEntry<BufferedImage> entry)
            throws IOException {
        if (gui != null && gui.getProject() != null) {
            ImageData<BufferedImage> open = gui.getImageData();
            if (open != null && entry.equals(gui.getProject().getEntry(open))) {
                return open;
            }
        }
        return read(entry);
    }

    /** Closes every server this object read from the project. A failure is logged, not thrown. */
    @Override
    public void close() {
        for (ImageServer<BufferedImage> server : servers) {
            try {
                server.close();
            } catch (Exception e) {
                logger.warn("Could not close the image server of {}: {}", server.getPath(), e.getMessage());
            }
        }
        servers.clear();
    }
}

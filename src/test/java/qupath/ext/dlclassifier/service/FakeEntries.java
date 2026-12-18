package qupath.ext.dlclassifier.service;

import java.awt.image.BufferedImage;
import java.lang.reflect.Proxy;
import java.util.ArrayList;
import java.util.List;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.WrappedBufferedImageServer;
import qupath.lib.projects.ProjectImageEntry;

/** Project entries for tests: each read opens a new in-memory server that records being closed. */
public final class FakeEntries {

    private FakeEntries() {}

    /** An in-memory server that records {@link #close()}. */
    public static final class TrackedServer extends WrappedBufferedImageServer {
        private final boolean failOnWidth;
        private volatile boolean closed;

        TrackedServer(String name, int width, int height, boolean failOnWidth) {
            super(name, new BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY));
            this.failOnWidth = failOnWidth;
        }

        @Override
        public int getWidth() {
            if (failOnWidth) {
                throw new IllegalStateException("cannot read " + getPath());
            }
            return super.getWidth();
        }

        @Override
        public void close() {
            closed = true;
        }

        /** @return true once closed */
        public boolean isClosed() {
            return closed;
        }
    }

    /** A fake entry and every server its reads opened. */
    public record Fake(ProjectImageEntry<BufferedImage> entry, List<TrackedServer> opened) {
        /** @return true when at least one server was opened and all of them were closed */
        public boolean allClosed() {
            return !opened.isEmpty() && opened.stream().allMatch(TrackedServer::isClosed);
        }
    }

    /**
     * @param name        image name
     * @param width       image width in pixels
     * @param height      image height in pixels
     * @param failOnWidth true for a server whose width cannot be read
     * @return an entry with no objects whose {@code readImageData()} opens a new tracked server each time
     */
    @SuppressWarnings("unchecked")
    public static Fake entry(String name, int width, int height, boolean failOnWidth) {
        List<TrackedServer> opened = new ArrayList<>();
        Object proxy = Proxy.newProxyInstance(
                FakeEntries.class.getClassLoader(), new Class<?>[] {ProjectImageEntry.class}, (p, method, args) -> {
                    switch (method.getName()) {
                        case "readImageData":
                            TrackedServer server = new TrackedServer(name, width, height, failOnWidth);
                            opened.add(server);
                            return new ImageData<BufferedImage>(server);
                        case "getImageName":
                        case "toString":
                            return name;
                        case "getID":
                            return "id-" + name;
                        case "equals":
                            return p == args[0];
                        case "hashCode":
                            return System.identityHashCode(p);
                        default:
                            throw new UnsupportedOperationException(method.getName());
                    }
                });
        return new Fake((ProjectImageEntry<BufferedImage>) proxy, opened);
    }
}

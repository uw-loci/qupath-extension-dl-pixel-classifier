package qupath.ext.dlclassifier.utilities;

import java.awt.image.BufferedImage;
import java.awt.image.WritableRaster;
import java.io.IOException;
import qupath.lib.images.servers.ImageServer;
import qupath.lib.regions.RegionRequest;

/**
 * Region reads that may extend past the image edge.
 */
public final class RegionReads {

    private RegionReads() {}

    /**
     * Reads a region, returning zeros for any part outside the image, as QuPath 0.7.0 did.
     * QuPath 0.7.1 throws for a request that leaves the image.
     *
     * <p>Along an axis that leaves the image, only the output pixels lying wholly inside it are
     * read, so the pixels kept are sampled at the requested downsample; the rest stay zero.
     *
     * @param server  image to read from
     * @param request region to read; its plane must exist in the image
     * @return an image of the size QuPath returns for the whole request, or null if the server
     *     returns null for the part inside the image
     * @throws IOException if the read fails
     */
    public static BufferedImage readRegionPadded(ImageServer<BufferedImage> server, RegionRequest request)
            throws IOException {
        int imgW = server.getWidth();
        int imgH = server.getHeight();
        if (request.getMinX() >= 0
                && request.getMinY() >= 0
                && request.getMaxX() <= imgW
                && request.getMaxY() <= imgH) {
            return server.readRegion(request);
        }
        double ds = request.getDownsample();
        int outW = (int) Math.max(1, Math.round(request.getWidth() / ds));
        int outH = (int) Math.max(1, Math.round(request.getHeight() / ds));
        int[] xs = insideSpan(request.getX(), request.getWidth(), imgW, ds, outW);
        int[] ys = insideSpan(request.getY(), request.getHeight(), imgH, ds, outH);

        RegionRequest inner = xs == null || ys == null
                ? RegionRequest.createInstance(request.getPath(), 1.0, 0, 0, 1, 1, request.getZ(), request.getT())
                : RegionRequest.createInstance(
                        request.getPath(),
                        ds,
                        xs[1],
                        ys[1],
                        xs[2] - xs[1],
                        ys[2] - ys[1],
                        request.getZ(),
                        request.getT());
        BufferedImage read = server.readRegion(inner);
        if (read == null) return null;
        WritableRaster out = read.getRaster().createCompatibleWritableRaster(outW, outH);
        if (xs != null && ys != null) out.setRect(xs[0], ys[0], read.getRaster());
        return new BufferedImage(read.getColorModel(), out, read.isAlphaPremultiplied(), null);
    }

    /**
     * The part of a request along one axis to read from inside the image.
     *
     * @param start  request start, full-resolution pixels
     * @param length request length, full-resolution pixels
     * @param extent image size along the axis
     * @param ds     downsample
     * @param out    output pixels along the axis
     * @return {@code {first output pixel, source start, source end}}, or null if the request
     *     misses the image along this axis
     */
    static int[] insideSpan(int start, int length, int extent, double ds, int out) {
        int lo = Math.max(start, 0);
        int hi = Math.min(start + length, extent);
        if (hi <= lo) return null;
        if (lo == start && hi == start + length) return new int[] {0, lo, hi};
        // Output pixels wholly inside [lo, hi), so the inner read keeps the scale ds.
        int j0 = lo == start ? 0 : (int) Math.ceil((lo - start) / ds - 1e-9);
        int j1 = hi == start + length ? out : (int) Math.floor((hi - start) / ds + 1e-9);
        if (j1 > j0) {
            int s0 = lo == start ? lo : Math.max(lo, start + (int) Math.ceil(j0 * ds - 1e-9));
            int s1 = hi == start + length ? hi : Math.min(hi, start + (int) Math.floor(j1 * ds + 1e-9));
            if (s1 > s0) return new int[] {j0, s0, s1};
        }
        return new int[] {(int) Math.round((lo - start) / ds), lo, hi};
    }
}

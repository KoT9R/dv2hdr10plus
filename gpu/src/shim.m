// Platform glue for dvgpu: libavcodec decode with VideoToolbox (frames stay CVPixelBuffers on
// the GPU side), zero-copy Metal textures over their IOSurfaces, and IOSurface-backed buffers
// built from raw yuv420p10le for the synthetic tests.
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <libavcodec/avcodec.h>
#include <libavcodec/bsf.h>
#include <libavformat/avformat.h>
#include <libavutil/dovi_meta.h>
#include <libavutil/hdr_dynamic_metadata.h>
#include <libavutil/hwcontext.h>
#include <libavutil/opt.h>

typedef struct {
    AVFormatContext *fmt;
    AVCodecContext *dec;
    AVPacket *pkt;
    AVBSFContext *layer_filter;
    int stream;
    int flushed;
    int bad_packets;
} Dec;

static enum AVPixelFormat pick_videotoolbox(AVCodecContext *c, const enum AVPixelFormat *f) {
    (void)c;
    for (; *f != AV_PIX_FMT_NONE; f++)
        if (*f == AV_PIX_FMT_VIDEOTOOLBOX) return *f;
    return AV_PIX_FMT_NONE;  // no software fallback: the GPU path needs CVPixelBuffers
}

static void dec_free(Dec *d) {
    if (!d) return;
    av_packet_free(&d->pkt);
    av_bsf_free(&d->layer_filter);
    avcodec_free_context(&d->dec);
    avformat_close_input(&d->fmt);
    free(d);
}

static void identify_dolby_av1_streams(AVFormatContext *fmt) {
    for (unsigned i = 0; i < fmt->nb_streams; i++) {
        AVCodecParameters *par = fmt->streams[i]->codecpar;
        if (par->codec_id == AV_CODEC_ID_NONE && par->codec_tag == MKTAG('d', 'a', 'v', '1')) par->codec_id = AV_CODEC_ID_AV1;
    }
}

static const AVCodec *hardware_capable_decoder(enum AVCodecID id) {
    return id == AV_CODEC_ID_AV1 ? avcodec_find_decoder_by_name("av1") : avcodec_find_decoder(id);
}

static int open_enhancement_layer_filter(Dec *d) {
    const AVStream *st = d->fmt->streams[d->stream];
    int r = av_bsf_alloc(av_bsf_get_by_name("dovi_split"), &d->layer_filter);
    if (r < 0) return r;
    if ((r = av_opt_set(d->layer_filter->priv_data, "mode", "el", 0)) < 0) return r;
    if ((r = avcodec_parameters_copy(d->layer_filter->par_in, st->codecpar)) < 0) return r;
    d->layer_filter->time_base_in = st->time_base;
    return av_bsf_init(d->layer_filter);
}

void *dec_open(const char *path, int enhancement_layer, char *err, int errlen) {
    Dec *d = calloc(1, sizeof(Dec));
    const AVCodec *codec = NULL;
    int r;
    if ((r = avformat_open_input(&d->fmt, path, NULL, NULL)) < 0) goto fail;
    identify_dolby_av1_streams(d->fmt);
    if ((r = avformat_find_stream_info(d->fmt, NULL)) < 0) goto fail;
    if ((r = av_find_best_stream(d->fmt, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0)) < 0) goto fail;
    d->stream = r;
    codec = hardware_capable_decoder(d->fmt->streams[r]->codecpar->codec_id);
    d->dec = avcodec_alloc_context3(codec);
    const AVCodecParameters *par = d->fmt->streams[d->stream]->codecpar;
    if (enhancement_layer) {
        if ((r = open_enhancement_layer_filter(d)) < 0) goto fail;
        par = d->layer_filter->par_out;
    }
    if ((r = avcodec_parameters_to_context(d->dec, par)) < 0) goto fail;
    if ((r = av_hwdevice_ctx_create(&d->dec->hw_device_ctx, AV_HWDEVICE_TYPE_VIDEOTOOLBOX, NULL, NULL, 0)) < 0)
        goto fail;
    d->dec->get_format = pick_videotoolbox;
    if ((r = avcodec_open2(d->dec, codec, NULL)) < 0) goto fail;
    d->pkt = av_packet_alloc();
    return d;
fail:
    av_strerror(r, err, errlen);
    dec_free(d);
    return NULL;
}

void dec_close(void *h) { dec_free(h); }

int dec_bad_packets(void *h) { return ((Dec *)h)->bad_packets; }

// Next frame in the decoder's output order (same as the ffmpeg CLI). *status: 1 frame, 0 end, <0 error.
void *dec_next(void *h, int *status) {
    Dec *d = h;
    AVFrame *f = av_frame_alloc();
    for (;;) {
        int r = avcodec_receive_frame(d->dec, f);
        if (r == 0) {
            *status = 1;
            return f;
        }
        if (r == AVERROR_EOF || (r == AVERROR(EAGAIN) && d->flushed)) {
            *status = 0;
            break;
        }
        if (r != AVERROR(EAGAIN)) {
            *status = r;
            break;
        }
        r = av_read_frame(d->fmt, d->pkt);
        if (r == AVERROR_EOF) {
            avcodec_send_packet(d->dec, NULL);
            d->flushed = 1;
            continue;
        }
        if (r < 0) {
            *status = r;
            break;
        }
        if (d->pkt->stream_index == d->stream) {
            if (d->layer_filter) {
                r = av_bsf_send_packet(d->layer_filter, d->pkt);
                if (r >= 0) r = av_bsf_receive_packet(d->layer_filter, d->pkt);
                if (r == AVERROR(EAGAIN)) continue;
                if (r < 0) {
                    *status = r;
                    break;
                }
            }
            r = avcodec_send_packet(d->dec, d->pkt);
            if (r == AVERROR_INVALIDDATA) d->bad_packets++;  // the CLI logs and goes on; so do we
            else if (r < 0) {
                av_packet_unref(d->pkt);
                *status = r;
                break;
            }
        }
        av_packet_unref(d->pkt);
    }
    av_frame_free(&f);
    return NULL;
}

void frame_free(void *fr) {
    AVFrame *f = fr;
    av_frame_free(&f);
}

// The CVPixelBuffer of a VideoToolbox frame, or NULL if the frame is not a hardware frame.
void *frame_pixbuf(void *fr) {
    AVFrame *f = fr;
    return f->format == AV_PIX_FMT_VIDEOTOOLBOX ? f->data[3] : NULL;
}

// Side data of the decoded frame that the calibration needs: m[0], m[1] = HDR10+ window 1
// maxscl[0] and average_maxrgb as coded (FFmpeg keeps them as num / 100000), m[2] = DV
// scene_refresh_flag. -1 where the side data is missing.
void frame_meta(void *fr, int32_t m[3]) {
    AVFrame *f = fr;
    m[0] = m[1] = m[2] = -1;
    AVFrameSideData *sd = av_frame_get_side_data(f, AV_FRAME_DATA_DYNAMIC_HDR_PLUS);
    if (sd) {
        const AVHDRPlusColorTransformParams *p = &((const AVDynamicHDRPlus *)sd->data)->params[0];
        if (((const AVDynamicHDRPlus *)sd->data)->num_windows >= 1 && p->maxscl[0].den == 100000 &&
            p->average_maxrgb.den == 100000) {
            m[0] = p->maxscl[0].num;
            m[1] = p->average_maxrgb.num;
        }
    }
    sd = av_frame_get_side_data(f, AV_FRAME_DATA_DOVI_METADATA);
    if (sd) m[2] = av_dovi_get_color((const AVDOVIMetadata *)sd->data)->scene_refresh_flag;
}

// Pixel format FourCC, IOSurface backing and size of a CVPixelBuffer.
void pixbuf_info(void *pb, uint32_t *fourcc, int *iosurface, size_t *w, size_t *h) {
    CVPixelBufferRef p = pb;
    *fourcc = CVPixelBufferGetPixelFormatType(p);
    *iosurface = CVPixelBufferGetIOSurface(p) != NULL;
    *w = CVPixelBufferGetWidth(p);
    *h = CVPixelBufferGetHeight(p);
}

void *texcache_create(void *device) {
    CVMetalTextureCacheRef c = NULL;
    if (CVMetalTextureCacheCreate(kCFAllocatorDefault, NULL, (__bridge id<MTLDevice>)device, NULL, &c) != kCVReturnSuccess)
        return NULL;
    return c;
}

// Zero-copy Metal texture over one plane. Returns the CVMetalTexture (release with cf_release once
// the GPU is done) and stores the MTLTexture, valid while the CVMetalTexture lives.
void *texcache_plane(void *cache, void *pb, size_t plane, unsigned long pixel_format, void **texture) {
    CVPixelBufferRef p = pb;
    CVMetalTextureRef t = NULL;
    CVReturn r = CVMetalTextureCacheCreateTextureFromImage(
        kCFAllocatorDefault, cache, p, NULL, (MTLPixelFormat)pixel_format, CVPixelBufferGetWidthOfPlane(p, plane),
        CVPixelBufferGetHeightOfPlane(p, plane), plane, &t);
    if (r != kCVReturnSuccess) return NULL;
    *texture = (__bridge void *)CVMetalTextureGetTexture(t);
    return t;
}

void texcache_flush(void *cache) { CVMetalTextureCacheFlush(cache, 0); }

void cf_release(void *p) { CFRelease(p); }

// IOSurface-backed 'x420' buffer (10 bits in the MSBs of 16, like p010) from planar yuv420p10le.
void *pixbuf_from_yuv420p10(const uint16_t *y, const uint16_t *u, const uint16_t *v, size_t w, size_t h) {
    NSDictionary *attrs = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}, (id)kCVPixelBufferMetalCompatibilityKey : @YES};
    CVPixelBufferRef pb = NULL;
    if (CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                            (__bridge CFDictionaryRef)attrs, &pb) != kCVReturnSuccess)
        return NULL;
    CVPixelBufferLockBaseAddress(pb, 0);
    uint8_t *p0 = CVPixelBufferGetBaseAddressOfPlane(pb, 0), *p1 = CVPixelBufferGetBaseAddressOfPlane(pb, 1);
    size_t s0 = CVPixelBufferGetBytesPerRowOfPlane(pb, 0), s1 = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);
    for (size_t r = 0; r < h; r++) {
        uint16_t *row = (uint16_t *)(p0 + r * s0);
        for (size_t x = 0; x < w; x++) row[x] = (uint16_t)(y[r * w + x] << 6);
    }
    for (size_t r = 0; r < h / 2; r++) {
        uint16_t *row = (uint16_t *)(p1 + r * s1);
        for (size_t i = 0; i < w / 2; i++) {
            row[2 * i] = (uint16_t)(u[r * (w / 2) + i] << 6);
            row[2 * i + 1] = (uint16_t)(v[r * (w / 2) + i] << 6);
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, 0);
    return pb;
}

// ---------------------------------------------------------------- composer input / output

// Dolby Vision RPU of one decoded frame, flattened for the composer (layout mirrored by DoviFrame
// in compose.rs and Reshape in its shader). Pivots are absolute, coefficients fixed point
// (int << coef_log2_denom | frac), as FFmpeg hands them over (libavutil/dovi_meta.h).
typedef struct {
    int32_t num_pivots;
    int32_t pivots[9];
    int32_t idc[8];         // 0 polynomial, 1 MMR
    int32_t poly_order[8];  // 1..2
    int32_t mmr_order[8];   // 1..3
    int64_t poly_coef[8][3];
    int64_t mmr_constant[8];
    int64_t mmr_coef[8][3][7];
} DoviComp;

typedef struct {
    DoviComp comp[3];
    int32_t bl_bit_depth, coef_log2_denom, vdr_bit_depth, disable_residual;
    int32_t bl_full_range, scene_refresh, signal_color_space, nlq_method;
    double ycc_to_rgb[9], ycc_offset[3], rgb_to_lms[9];
    int32_t l1[3];  // L1 min_pq, max_pq, avg_pq; -1 when the frame has no L1
    int32_t el_bit_depth;
    int64_t residual_slope[3], residual_threshold[3], residual_limit[3];
    int32_t residual_offset[3];
} DoviFrame;

// 1 if the frame carries Dolby Vision metadata (copied into *out), 0 otherwise.
int frame_dovi(void *fr, DoviFrame *out) {
    AVFrame *f = fr;
    AVFrameSideData *sd = av_frame_get_side_data(f, AV_FRAME_DATA_DOVI_METADATA);
    if (!sd) return 0;
    const AVDOVIMetadata *m = (const AVDOVIMetadata *)sd->data;
    const AVDOVIRpuDataHeader *h = av_dovi_get_header(m);
    const AVDOVIDataMapping *mp = av_dovi_get_mapping(m);
    const AVDOVIColorMetadata *c = av_dovi_get_color(m);
    memset(out, 0, sizeof(*out));
    for (int k = 0; k < 3; k++) {
        const AVDOVIReshapingCurve *s = &mp->curves[k];
        DoviComp *d = &out->comp[k];
        d->num_pivots = s->num_pivots;
        for (int i = 0; i < s->num_pivots && i < 9; i++) d->pivots[i] = s->pivots[i];
        for (int i = 0; i + 1 < s->num_pivots && i < 8; i++) {
            d->idc[i] = s->mapping_idc[i];
            d->poly_order[i] = s->poly_order[i];
            d->mmr_order[i] = s->mmr_order[i];
            d->mmr_constant[i] = s->mmr_constant[i];
            for (int j = 0; j < 3; j++) d->poly_coef[i][j] = s->poly_coef[i][j];
            for (int o = 0; o < 3; o++)
                for (int j = 0; j < 7; j++) d->mmr_coef[i][o][j] = s->mmr_coef[i][o][j];
        }
    }
    out->bl_bit_depth = h->bl_bit_depth;
    out->coef_log2_denom = h->coef_log2_denom;
    out->vdr_bit_depth = h->vdr_bit_depth;
    out->disable_residual = h->disable_residual_flag;
    out->bl_full_range = h->bl_video_full_range_flag;
    out->scene_refresh = c->scene_refresh_flag;
    out->signal_color_space = c->signal_color_space;
    out->nlq_method = mp->nlq_method_idc;
    for (int i = 0; i < 9; i++) {
        out->ycc_to_rgb[i] = av_q2d(c->ycc_to_rgb_matrix[i]);
        out->rgb_to_lms[i] = av_q2d(c->rgb_to_lms_matrix[i]);
    }
    for (int i = 0; i < 3; i++) out->ycc_offset[i] = av_q2d(c->ycc_to_rgb_offset[i]);
    const AVDOVIDmData *l1 = av_dovi_find_level(m, 1);
    out->l1[0] = l1 ? l1->l1.min_pq : -1;
    out->l1[1] = l1 ? l1->l1.max_pq : -1;
    out->l1[2] = l1 ? l1->l1.avg_pq : -1;
    out->el_bit_depth = h->el_bit_depth;
    for (int k = 0; k < 3; k++) {
        out->residual_slope[k] = (int64_t)mp->nlq[k].linear_deadzone_slope;
        out->residual_threshold[k] = (int64_t)mp->nlq[k].linear_deadzone_threshold;
        out->residual_limit[k] = (int64_t)mp->nlq[k].vdr_in_max;
        out->residual_offset[k] = mp->nlq[k].nlq_offset;
    }
    return 1;
}

// Empty IOSurface-backed 'x420' buffer: the composer's output when no encoder is attached.
void *pixbuf_create(size_t w, size_t h) {
    NSDictionary *attrs = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}, (id)kCVPixelBufferMetalCompatibilityKey : @YES};
    CVPixelBufferRef pb = NULL;
    if (CVPixelBufferCreate(kCFAllocatorDefault, w, h, kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                            (__bridge CFDictionaryRef)attrs, &pb) != kCVReturnSuccess)
        return NULL;
    return pb;
}

// Presentation timestamp of a decoded frame in the stream time base (best effort).
int64_t frame_pts(void *fr) {
    AVFrame *f = fr;
    return f->best_effort_timestamp != AV_NOPTS_VALUE ? f->best_effort_timestamp : f->pts;
}

// out: time base num, den; average frame rate num, den; bit rate (0 if unknown)
void dec_info(void *h, int64_t out[5]) {
    Dec *d = h;
    AVStream *st = d->fmt->streams[d->stream];
    out[0] = st->time_base.num;
    out[1] = st->time_base.den;
    out[2] = st->avg_frame_rate.num;
    out[3] = st->avg_frame_rate.den;
    out[4] = st->codecpar->bit_rate;
}

// Writes an 'x420' buffer as one yuv420p10le frame to fd (for an external encoder). 0 on success.
int pixbuf_write_yuv420p10(void *pbv, int fd) {
    CVPixelBufferRef pb = pbv;
    if (CVPixelBufferLockBaseAddress(pb, kCVPixelBufferLock_ReadOnly) != kCVReturnSuccess) return -1;
    const size_t w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb);
    const uint8_t *py = CVPixelBufferGetBaseAddressOfPlane(pb, 0), *pc = CVPixelBufferGetBaseAddressOfPlane(pb, 1);
    const size_t sy = CVPixelBufferGetBytesPerRowOfPlane(pb, 0), sc = CVPixelBufferGetBytesPerRowOfPlane(pb, 1);
    uint16_t *buf = malloc(w * h * 3);
    uint16_t *y = buf, *u = buf + w * h, *v = u + w * h / 4;
    for (size_t j = 0; j < h; j++) {
        const uint16_t *row = (const uint16_t *)(py + j * sy);
        for (size_t i = 0; i < w; i++) y[j * w + i] = row[i] >> 6;
    }
    for (size_t j = 0; j < h / 2; j++) {
        const uint16_t *row = (const uint16_t *)(pc + j * sc);
        for (size_t i = 0; i < w / 2; i++) {
            u[j * (w / 2) + i] = row[2 * i] >> 6;
            v[j * (w / 2) + i] = row[2 * i + 1] >> 6;
        }
    }
    CVPixelBufferUnlockBaseAddress(pb, kCVPixelBufferLock_ReadOnly);
    const uint8_t *p = (const uint8_t *)buf;
    size_t left = w * h * 3, rc = 0;
    while (left > 0) {
        ssize_t k = write(fd, p, left);
        if (k <= 0) { rc = 1; break; }
        p += k;
        left -= (size_t)k;
    }
    free(buf);
    return (int)rc;
}

// ---------------------------------------------------------------- profiling (dvgpu compose --timeline)
#include <mach/mach_time.h>

// Host time in ns, the clock of MTLCommandBuffer.GPUStartTime/GPUEndTime (mach_absolute_time).
uint64_t now_ns(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return mach_absolute_time() * tb.numer / tb.denom;
}

void cmdbuf_gpu_times(void *cmd, uint64_t *start_ns, uint64_t *end_ns) {
    id<MTLCommandBuffer> c = (__bridge id<MTLCommandBuffer>)cmd;
    *start_ns = (uint64_t)(c.GPUStartTime * 1e9);
    *end_ns = (uint64_t)(c.GPUEndTime * 1e9);
}

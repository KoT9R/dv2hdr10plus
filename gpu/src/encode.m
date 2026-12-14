// HEVC Main10 encoding of composed frames with VideoToolbox, written as an Annex-B elementary stream.
//
// The composer draws into buffers from the session's own pool (IOSurface 'x420', Metal-compatible),
// so the encoder reads the frame where the GPU wrote it. VideoToolbox adds no HDR metadata
// (HDRMetadataInsertionMode None): the static metadata (mastering display colour volume, content
// light level) is ours, passed in as ready prefix SEI NAL units and written after the parameter sets
// of every sync sample. HDR10+ is injected later by the HDR10+ part of the pipeline.
//
// With analysis on (enc_open analyse = 1), every sample the encoder hands over also goes, as it is, into a
// second VideoToolbox session, a decoder (a separate hardware block): the decoded frames come back through
// enc_dec_pop while the encoder keeps working, so the HDR10+ statistics of the output need no later pass.
// The frame index travels with the sample: sourceFrameRefcon of the encoder call, then of the decode call.
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <VideoToolbox/VideoToolbox.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>

typedef struct {
    VTCompressionSessionRef session;
    FILE *out;
    uint8_t *sei;  // Annex-B prefix SEI NAL units, start codes included
    size_t sei_len;
    _Atomic int64_t frames_in, frames_out, dropped, sync_samples;
    _Atomic int32_t error;
    // one entry per encoded sample, in output (decode) order: source frame index, host time, pts, sync
    int64_t *log_idx, *log_pts;
    uint64_t *log_t;
    int32_t *log_sync;
    size_t log_n, log_cap;
    // analysis: decoder session and the queue of decoded frames (buffer retained, source frame index)
    int analyse;
    VTDecompressionSessionRef dsession;
    pthread_mutex_t qm;
    pthread_cond_t qc;
    CVPixelBufferRef *q_pb;
    int64_t *q_idx;
    size_t q_head, q_len, q_cap;
    _Atomic int64_t dec_in, dec_out;
    _Atomic int32_t dec_error;
} Enc;

uint64_t now_ns(void);  // shim.m

static void log_sample(Enc *e, int64_t idx, int64_t pts, int sync) {
    if (e->log_n == e->log_cap) {
        e->log_cap = e->log_cap ? 2 * e->log_cap : 1024;
        e->log_idx = realloc(e->log_idx, e->log_cap * sizeof(int64_t));
        e->log_pts = realloc(e->log_pts, e->log_cap * sizeof(int64_t));
        e->log_t = realloc(e->log_t, e->log_cap * sizeof(uint64_t));
        e->log_sync = realloc(e->log_sync, e->log_cap * sizeof(int32_t));
    }
    e->log_idx[e->log_n] = idx;
    e->log_pts[e->log_n] = pts;
    e->log_t[e->log_n] = now_ns();
    e->log_sync[e->log_n] = sync;
    e->log_n++;
}

static void on_decoded(void *ref, void *src_ref, OSStatus status, VTDecodeInfoFlags flags, CVImageBufferRef img,
                       CMTime pts, CMTime dur) {
    (void)flags, (void)pts, (void)dur;
    Enc *e = ref;
    pthread_mutex_lock(&e->qm);
    if (status != noErr || !img) {
        if (!atomic_load(&e->dec_error)) atomic_store(&e->dec_error, status != noErr ? (int32_t)status : -10);
    } else {
        if (e->q_len == e->q_cap) {  // grow the ring, unwrapping it
            size_t cap = e->q_cap ? 2 * e->q_cap : 64;
            CVPixelBufferRef *pb = malloc(cap * sizeof(*pb));
            int64_t *idx = malloc(cap * sizeof(*idx));
            for (size_t i = 0; i < e->q_len; i++) {
                pb[i] = e->q_pb[(e->q_head + i) % e->q_cap];
                idx[i] = e->q_idx[(e->q_head + i) % e->q_cap];
            }
            free(e->q_pb);
            free(e->q_idx);
            e->q_pb = pb, e->q_idx = idx, e->q_head = 0, e->q_cap = cap;
        }
        const size_t t = (e->q_head + e->q_len) % e->q_cap;
        e->q_pb[t] = CVPixelBufferRetain(img);
        e->q_idx[t] = (int64_t)(intptr_t)src_ref - 1;
        e->q_len++;
        atomic_fetch_add(&e->dec_out, 1);
    }
    pthread_cond_signal(&e->qc);
    pthread_mutex_unlock(&e->qm);
}

// Second session: decodes the encoder's sample as it is (same parameter sets, same slices as the file).
static void analyse_sample(Enc *e, CMSampleBufferRef sb, void *frame_ref) {
    CMFormatDescriptionRef fd = CMSampleBufferGetFormatDescription(sb);
    if (!e->dsession) {
        NSDictionary *dst = @{
            (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange),
            (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
            (id)kCVPixelBufferMetalCompatibilityKey : @YES,
        };
        NSDictionary *spec = @{(id)kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder : @YES};
        VTDecompressionOutputCallbackRecord cb = {on_decoded, e};
        OSStatus st = VTDecompressionSessionCreate(kCFAllocatorDefault, fd, (__bridge CFDictionaryRef)spec,
                                                   (__bridge CFDictionaryRef)dst, &cb, &e->dsession);
        if (st != noErr) {
            atomic_store(&e->dec_error, (int32_t)st);
            return;
        }
    } else if (!VTDecompressionSessionCanAcceptFormatDescription(e->dsession, fd)) {
        atomic_store(&e->dec_error, -11);
        return;
    }
    VTDecodeInfoFlags info = 0;
    OSStatus st = VTDecompressionSessionDecodeFrame(e->dsession, sb, kVTDecodeFrame_EnableAsynchronousDecompression,
                                                    frame_ref, &info);
    if (st != noErr) {
        atomic_store(&e->dec_error, (int32_t)st);
        return;
    }
    atomic_fetch_add(&e->dec_in, 1);
}

static const uint8_t START[4] = {0, 0, 0, 1};

static void put_nal(Enc *e, const uint8_t *p, size_t n) {
    fwrite(START, 1, 4, e->out);
    fwrite(p, 1, n, e->out);
}

static void on_encoded(void *ref, void *frame_ref, OSStatus status, VTEncodeInfoFlags flags, CMSampleBufferRef sb) {
    Enc *e = ref;
    const uint64_t t_out = now_ns();
    if (status != noErr) {
        atomic_store(&e->error, (int32_t)status);
        return;
    }
    if (!sb || (flags & kVTEncodeInfo_FrameDropped)) {
        atomic_fetch_add(&e->dropped, 1);
        return;
    }
    bool sync = true;
    CFArrayRef att = CMSampleBufferGetSampleAttachmentsArray(sb, false);
    if (att && CFArrayGetCount(att) > 0) {
        CFDictionaryRef d = CFArrayGetValueAtIndex(att, 0);
        CFBooleanRef not_sync = NULL;
        if (CFDictionaryGetValueIfPresent(d, kCMSampleAttachmentKey_NotSync, (const void **)&not_sync) && not_sync &&
            CFBooleanGetValue(not_sync))
            sync = false;
    }
    CMFormatDescriptionRef fd = CMSampleBufferGetFormatDescription(sb);
    size_t n_ps = 0;
    int hlen = 4;
    if (CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(fd, 0, NULL, NULL, &n_ps, &hlen) != noErr) {
        atomic_store(&e->error, -1);
        return;
    }
    CMBlockBufferRef bb = CMSampleBufferGetDataBuffer(sb);
    size_t len = CMBlockBufferGetDataLength(bb);
    uint8_t *data = malloc(len);
    if (CMBlockBufferCopyDataBytes(bb, 0, len, data) != kCMBlockBufferNoErr) {
        free(data);
        atomic_store(&e->error, -2);
        return;
    }
    size_t pos = 0;
    bool headers_done = !sync;
    while (pos + hlen <= len) {
        size_t n = 0;
        for (int i = 0; i < hlen; i++) n = (n << 8) | data[pos + i];
        pos += hlen;
        if (n == 0 || pos + n > len) {
            atomic_store(&e->error, -3);
            break;
        }
        const int type = (data[pos] >> 1) & 0x3f;
        if (!headers_done && type != 35) {  // an access unit delimiter stays first
            for (size_t i = 0; i < n_ps; i++) {
                const uint8_t *ps = NULL;
                size_t ps_len = 0;
                CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(fd, i, &ps, &ps_len, NULL, NULL);
                put_nal(e, ps, ps_len);
            }
            fwrite(e->sei, 1, e->sei_len, e->out);
            headers_done = true;
        }
        put_nal(e, data + pos, n);
        pos += n;
    }
    free(data);
    log_sample(e, (int64_t)(intptr_t)frame_ref - 1, CMSampleBufferGetPresentationTimeStamp(sb).value, sync);
    e->log_t[e->log_n - 1] = t_out;  // when VideoToolbox handed the sample over, before our write
    if (sync) atomic_fetch_add(&e->sync_samples, 1);
    atomic_fetch_add(&e->frames_out, 1);
    if (e->analyse) analyse_sample(e, sb, frame_ref);
}

static int set(Enc *e, CFStringRef key, CFTypeRef value, char *err, int errlen) {
    OSStatus st = VTSessionSetProperty(e->session, key, value);
    if (st != noErr) snprintf(err, errlen, "VTSessionSetProperty %s: %d", CFStringGetCStringPtr(key, kCFStringEncodingUTF8), (int)st);
    return st == noErr;
}

void enc_close(void *h);

// speed: 0 quality first, 1 kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality.
// bitrate > 0: AverageBitRate in bit/s; otherwise quality in (0, 1].
void *enc_open(const char *path, int w, int h, double fps, int speed, double bitrate, double quality, double key_s,
               const uint8_t *sei, size_t sei_len, int analyse, char *err, int errlen) {
    Enc *e = calloc(1, sizeof(Enc));
    e->analyse = analyse;
    pthread_mutex_init(&e->qm, NULL);
    pthread_cond_init(&e->qc, NULL);
    e->out = fopen(path, "wb");
    if (!e->out) {
        snprintf(err, errlen, "cannot write %s", path);
        free(e);
        return NULL;
    }
    setvbuf(e->out, NULL, _IOFBF, 1 << 22);
    e->sei = malloc(sei_len);
    memcpy(e->sei, sei, sei_len);
    e->sei_len = sei_len;
    NSDictionary *src = @{
        (id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange),
        (id)kCVPixelBufferWidthKey : @(w),
        (id)kCVPixelBufferHeightKey : @(h),
        (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
        (id)kCVPixelBufferMetalCompatibilityKey : @YES,
    };
    NSDictionary *spec = @{(id)kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder : @YES};
    OSStatus st = VTCompressionSessionCreate(kCFAllocatorDefault, w, h, kCMVideoCodecType_HEVC, (__bridge CFDictionaryRef)spec,
                                             (__bridge CFDictionaryRef)src, NULL, on_encoded, e, &e->session);
    if (st != noErr) {
        snprintf(err, errlen, "VTCompressionSessionCreate: %d", (int)st);
        enc_close(e);
        return NULL;
    }
    if (!set(e, kVTCompressionPropertyKey_ProfileLevel, kVTProfileLevel_HEVC_Main10_AutoLevel, err, errlen) ||
        !set(e, kVTCompressionPropertyKey_RealTime, kCFBooleanFalse, err, errlen) ||
        !set(e, kVTCompressionPropertyKey_AllowFrameReordering, kCFBooleanTrue, err, errlen) ||
        !set(e, kVTCompressionPropertyKey_ExpectedFrameRate, (__bridge CFTypeRef) @(fps), err, errlen) ||
        !set(e, kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration, (__bridge CFTypeRef) @(key_s), err, errlen) ||
        !set(e, kVTCompressionPropertyKey_ColorPrimaries, kCVImageBufferColorPrimaries_ITU_R_2020, err, errlen) ||
        !set(e, kVTCompressionPropertyKey_TransferFunction, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, err, errlen) ||
        !set(e, kVTCompressionPropertyKey_YCbCrMatrix, kCVImageBufferYCbCrMatrix_ITU_R_2020, err, errlen) ||
        !set(e, kVTCompressionPropertyKey_HDRMetadataInsertionMode, kVTHDRMetadataInsertionMode_None, err, errlen) ||
        !set(e, kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality, speed ? kCFBooleanTrue : kCFBooleanFalse, err,
             errlen) ||
        !(bitrate > 0 ? set(e, kVTCompressionPropertyKey_AverageBitRate, (__bridge CFTypeRef) @((int64_t)bitrate), err, errlen)
                      : set(e, kVTCompressionPropertyKey_Quality, (__bridge CFTypeRef) @(quality), err, errlen))) {
        enc_close(e);
        return NULL;
    }
    if ((st = VTCompressionSessionPrepareToEncodeFrames(e->session)) != noErr) {
        snprintf(err, errlen, "PrepareToEncodeFrames: %d", (int)st);
        enc_close(e);
        return NULL;
    }
    return e;
}

// A buffer from the session's pool, tagged BT.2020 / PQ / left chroma siting; NULL on failure.
void *enc_pixbuf(void *h) {
    Enc *e = h;
    CVPixelBufferPoolRef pool = VTCompressionSessionGetPixelBufferPool(e->session);
    CVPixelBufferRef pb = NULL;
    if (!pool || CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pb) != kCVReturnSuccess) return NULL;
    CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ,
                          kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferChromaLocationTopFieldKey, kCVImageBufferChromaLocation_Left, kCVAttachmentMode_ShouldPropagate);
    CVBufferSetAttachment(pb, kCVImageBufferChromaLocationBottomFieldKey, kCVImageBufferChromaLocation_Left,
                          kCVAttachmentMode_ShouldPropagate);
    return pb;
}

// Encodes one frame (presentation order); VideoToolbox retains the buffer. Returns 0 or an OSStatus.
int enc_frame(void *h, void *pb, int64_t pts, int32_t timescale, int64_t index) {
    Enc *e = h;
    int32_t pending = atomic_load(&e->error);
    if (pending) return pending;
    OSStatus st = VTCompressionSessionEncodeFrame(e->session, pb, CMTimeMake(pts, timescale), kCMTimeInvalid, NULL,
                                                  (void *)(intptr_t)(index + 1), NULL);
    if (st == noErr) atomic_fetch_add(&e->frames_in, 1);
    return st;
}

// Flushes, writes out the rest and reports counts; returns 0 or the first error.
int enc_finish(void *h, int64_t counts[4]) {
    Enc *e = h;
    OSStatus st = VTCompressionSessionCompleteFrames(e->session, kCMTimeInvalid);
    if (st != noErr && !atomic_load(&e->error)) atomic_store(&e->error, (int32_t)st);
    counts[0] = atomic_load(&e->frames_in);
    counts[1] = atomic_load(&e->frames_out);
    counts[2] = atomic_load(&e->dropped);
    counts[3] = atomic_load(&e->sync_samples);
    if (fflush(e->out) != 0 && !atomic_load(&e->error)) atomic_store(&e->error, -4);
    return atomic_load(&e->error);
}

// Next decoded frame of the analysis session: 1 = got one (*pb retained, caller releases), 0 = none yet (wait = 0)
// or none left (wait = 1 after enc_dec_finish), < 0 = decoder error.
int enc_dec_pop(void *h, void **pb, int64_t *idx, int wait) {
    Enc *e = h;
    pthread_mutex_lock(&e->qm);
    while (wait && !e->q_len && !atomic_load(&e->dec_error) && atomic_load(&e->dec_out) < atomic_load(&e->dec_in))
        pthread_cond_wait(&e->qc, &e->qm);
    int r = 0;
    if (atomic_load(&e->dec_error)) {
        r = atomic_load(&e->dec_error);
    } else if (e->q_len) {
        *pb = e->q_pb[e->q_head];
        *idx = e->q_idx[e->q_head];
        e->q_head = (e->q_head + 1) % e->q_cap;
        e->q_len--;
        r = 1;
    }
    pthread_mutex_unlock(&e->qm);
    return r;
}

// After enc_finish: waits until the decoder has delivered every frame. counts: decode calls, frames out.
int enc_dec_finish(void *h, int64_t counts[2]) {
    Enc *e = h;
    if (e->dsession) {
        VTDecompressionSessionFinishDelayedFrames(e->dsession);
        VTDecompressionSessionWaitForAsynchronousFrames(e->dsession);
    }
    counts[0] = atomic_load(&e->dec_in);
    counts[1] = atomic_load(&e->dec_out);
    return atomic_load(&e->dec_error);
}

size_t enc_log_count(void *h) { return ((Enc *)h)->log_n; }

void enc_log_get(void *h, size_t i, int64_t *idx, uint64_t *t, int64_t *pts, int32_t *sync) {
    Enc *e = h;
    *idx = e->log_idx[i];
    *t = e->log_t[i];
    *pts = e->log_pts[i];
    *sync = e->log_sync[i];
}

void enc_close(void *h) {
    Enc *e = h;
    if (!e) return;
    free(e->log_idx);
    free(e->log_pts);
    free(e->log_t);
    free(e->log_sync);
    if (e->session) {
        VTCompressionSessionInvalidate(e->session);
        CFRelease(e->session);
    }
    if (e->dsession) {
        VTDecompressionSessionInvalidate(e->dsession);
        CFRelease(e->dsession);
    }
    for (size_t i = 0; i < e->q_len; i++) CVPixelBufferRelease(e->q_pb[(e->q_head + i) % e->q_cap]);
    free(e->q_pb);
    free(e->q_idx);
    pthread_mutex_destroy(&e->qm);
    pthread_cond_destroy(&e->qc);
    if (e->out) fclose(e->out);
    free(e->sei);
    free(e);
}

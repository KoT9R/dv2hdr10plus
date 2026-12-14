#import <Foundation/Foundation.h>
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <stdio.h>

typedef struct {
    uint32_t offset, length;
} Insertion;

static int read_insertion(FILE *file, Insertion *next, uint8_t **bytes) {
    if (fread(next, sizeof(*next), 1, file) != 1) return AVERROR_EOF;
    *bytes = realloc(*bytes, next->length ? next->length : 1);
    return fread(*bytes, 1, next->length, file) == next->length ? 0 : AVERROR_INVALIDDATA;
}

static int packet_with_insertion(const AVPacket *source, AVPacket *grown, const Insertion *insertion, const uint8_t *bytes) {
    if (insertion->offset > (uint32_t)source->size) return AVERROR_INVALIDDATA;
    int r = av_new_packet(grown, source->size + (int)insertion->length);
    if (r < 0) return r;
    memcpy(grown->data, source->data, insertion->offset);
    memcpy(grown->data + insertion->offset, bytes, insertion->length);
    memcpy(grown->data + insertion->offset + insertion->length, source->data + insertion->offset,
           source->size - insertion->offset);
    return av_packet_copy_props(grown, source);
}

int remux_video_with_insertions(const char *source, const char *insertions, const char *destination, int64_t *packets,
                                char *err, int errlen) {
    AVFormatContext *in = NULL, *out = NULL;
    AVPacket *packet = av_packet_alloc(), *grown = av_packet_alloc();
    uint8_t *bytes = NULL;
    Insertion insertion;
    int r, video;
    FILE *file = fopen(insertions, "rb");
    *packets = 0;
    if (!file) {
        r = AVERROR(errno);
        goto done;
    }
    if ((r = avformat_open_input(&in, source, NULL, NULL)) < 0) goto done;
    if ((r = avformat_find_stream_info(in, NULL)) < 0) goto done;
    if ((r = av_find_best_stream(in, AVMEDIA_TYPE_VIDEO, -1, -1, NULL, 0)) < 0) goto done;
    video = r;
    if ((r = avformat_alloc_output_context2(&out, NULL, "matroska", destination)) < 0) goto done;
    out->strict_std_compliance = FF_COMPLIANCE_UNOFFICIAL;
    AVStream *from = in->streams[video], *to = avformat_new_stream(out, NULL);
    if ((r = avcodec_parameters_copy(to->codecpar, from->codecpar)) < 0) goto done;
    to->codecpar->codec_tag = 0;
    to->time_base = from->time_base;
    to->avg_frame_rate = from->avg_frame_rate;
    if ((r = avio_open(&out->pb, destination, AVIO_FLAG_WRITE)) < 0) goto done;
    if ((r = avformat_write_header(out, NULL)) < 0) goto done;
    while ((r = av_read_frame(in, packet)) >= 0) {
        if (packet->stream_index == video) {
            if ((r = read_insertion(file, &insertion, &bytes)) < 0) goto done;
            if ((r = packet_with_insertion(packet, grown, &insertion, bytes)) < 0) goto done;
            av_packet_rescale_ts(grown, from->time_base, to->time_base);
            grown->stream_index = 0;
            if ((r = av_interleaved_write_frame(out, grown)) < 0) goto done;
            (*packets)++;
        }
        av_packet_unref(packet);
    }
    if (r != AVERROR_EOF) goto done;
    if (read_insertion(file, &insertion, &bytes) != AVERROR_EOF) {
        r = AVERROR_INVALIDDATA;
        goto done;
    }
    r = av_write_trailer(out);
done:
    if (r < 0) av_strerror(r, err, errlen);
    if (out && out->pb) avio_closep(&out->pb);
    avformat_free_context(out);
    avformat_close_input(&in);
    av_packet_free(&packet);
    av_packet_free(&grown);
    free(bytes);
    if (file) fclose(file);
    return r < 0 ? r : 0;
}

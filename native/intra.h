#ifndef INTRA_H
#define INTRA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Shared library surface used by cloudpac.codec.

   intra_encode / intra_decode are stateless: every frame is a full intra picture.
   A stream keeps the last frame's quantized blocks and may send only the blocks
   that changed. Create one stream for the encoder and another for the decoder.
   intra_isa returns "avx2", "neon", or "scalar". INTRA_THREADS sets the
   total codec thread count (default 1).
*/
#if defined(_WIN32) && defined(INTRA_BUILD)
#define INTRA_API __declspec(dllexport)
#elif defined(_WIN32)
#define INTRA_API
#else
#define INTRA_API __attribute__((visibility("default")))
#endif

typedef struct intra_stream intra_stream;

INTRA_API int intra_encode(const uint8_t* rgb, int width, int height, int quality, uint8_t* out, int out_cap);
INTRA_API int intra_encode_pixel_exact(const uint8_t* rgb, int width, int height, uint8_t* out, int out_cap);
INTRA_API int intra_decode(const uint8_t* data, int data_len, uint8_t* rgb, int rgb_cap, int* width, int* height);
INTRA_API const char* intra_isa(void);

/* keyframe_interval: 1 = every frame intra, 0 = inter after first, N = I every N. */
INTRA_API intra_stream* intra_stream_create(int keyframe_interval);
INTRA_API void intra_stream_set_palette(intra_stream* stream, int enabled);
INTRA_API void intra_stream_destroy(intra_stream* stream);
INTRA_API int intra_stream_encode(intra_stream* stream, const uint8_t* rgb, int width, int height, int quality, uint8_t* out, int out_cap);
INTRA_API int intra_stream_decode(intra_stream* stream, const uint8_t* data, int data_len, uint8_t* rgb, int rgb_cap, int* width, int* height);

#ifdef __cplusplus
}
#endif

#endif

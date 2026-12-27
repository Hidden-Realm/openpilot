// One picture of the drive view, from lists that Python has filled.
//
// Every call from Python into OpenGL costs several microseconds on the comma's slow cores, and a
// picture takes some two hundred. This makes them all in one. It needs no library, not even C's: the
// OpenGL functions are handed over. renderer.py does exactly the same without it where it does not load.
//
// Build: see build.sh. The interface is draw() alone; VERSION changes with it.

typedef unsigned int u32;
typedef int i32;
typedef float f32;

#define VERSION 1
i32 pine_draw_version(void) { return VERSION; }

enum { USE_PROGRAM, UNIFORM1F, UNIFORM2F, UNIFORM3F, UNIFORM4F, UNIFORM_MATRIX, BIND_ARRAY, DRAW_ELEMENTS, DRAW_ARRAYS, BIND_FRAMEBUFFER, VIEWPORT,
       CLEAR_COLOR, CLEAR, ENABLE, DISABLE, DEPTH_MASK, BLEND_SEPARATE, BLIT, INVALIDATE };

typedef struct {
  u32 scene, resolved, sky, strips, models, empty;                                   // framebuffers, programs, the empty vertex array
  i32 horizon, strip_camera, strip_place, strip_part;                                // where the uniforms are
  i32 model_camera, eye, place, heading, paint, fade, glow;
  i32 width, height;
  f32 background[3], level, camera[16], viewer[3];
} Frame;

typedef struct { u32 array; i32 first, count; f32 place[4], part[4]; } Layer;       // a piece of something flat
typedef struct { u32 array; i32 count; f32 place[4], heading[2], paint[3], fade, glow[4]; } Model;

#define CALL(index, ...) ((void (*)(__VA_ARGS__))gl[index])

static int differs(const f32 *a, const f32 *b, int count) {
  for (int i = 0; i < count; i++) if (a[i] != b[i]) return 1;
  return 0;
}

void pine_draw(void *const *gl, const Frame *frame, const Layer *layers, i32 layer_count, const Model *models, i32 model_count) {
  CALL(BIND_FRAMEBUFFER, u32, u32)(0x8D40, frame->scene);
  CALL(VIEWPORT, i32, i32, i32, i32)(0, 0, frame->width, frame->height);
  CALL(DISABLE, u32)(0x0C11);  // scissor test
  CALL(DEPTH_MASK, unsigned char)(1);
  CALL(CLEAR_COLOR, f32, f32, f32, f32)(frame->background[0], frame->background[1], frame->background[2], 1.0f);
  CALL(CLEAR, u32)(0x4100);
  CALL(DISABLE, u32)(0x0B44);  // culling
  CALL(DISABLE, u32)(0x0B71);  // depth test
  CALL(DISABLE, u32)(0x0BE2);  // blending

  CALL(USE_PROGRAM, u32)(frame->sky);
  CALL(UNIFORM1F, i32, f32)(frame->horizon, frame->level);
  CALL(BIND_ARRAY, u32)(frame->empty);
  CALL(DRAW_ARRAYS, u32, i32, i32)(4, 0, 3);

  CALL(ENABLE, u32)(0x0BE2);
  CALL(BLEND_SEPARATE, u32, u32, u32, u32)(0x0302, 0x0303, 1, 0x0303);
  CALL(USE_PROGRAM, u32)(frame->strips);
  CALL(UNIFORM_MATRIX, i32, i32, unsigned char, const f32 *)(frame->strip_camera, 1, 0, frame->camera);
  u32 bound = frame->empty;
  for (int i = 0; i < layer_count; i++) {
    const Layer *layer = layers + i;
    if (!i || differs(layer->place, layer[-1].place, 4))
      CALL(UNIFORM4F, i32, f32, f32, f32, f32)(frame->strip_place, layer->place[0], layer->place[1], layer->place[2], layer->place[3]);
    if (!i || differs(layer->part, layer[-1].part, 4))
      CALL(UNIFORM4F, i32, f32, f32, f32, f32)(frame->strip_part, layer->part[0], layer->part[1], layer->part[2], layer->part[3]);
    if (layer->array != bound) CALL(BIND_ARRAY, u32)(bound = layer->array);
    CALL(DRAW_ELEMENTS, u32, i32, u32, const void *)(4, layer->count, 0x1403, (const void *)(unsigned long)(layer->first * 2));
  }

  CALL(ENABLE, u32)(0x0B71);
  CALL(ENABLE, u32)(0x0B44);
  CALL(USE_PROGRAM, u32)(frame->models);
  CALL(UNIFORM_MATRIX, i32, i32, unsigned char, const f32 *)(frame->model_camera, 1, 0, frame->camera);
  CALL(UNIFORM3F, i32, f32, f32, f32)(frame->eye, frame->viewer[0], frame->viewer[1], frame->viewer[2]);
  for (int i = 0; i < model_count; i++) {
    const Model *model = models + i;
    CALL(UNIFORM4F, i32, f32, f32, f32, f32)(frame->place, model->place[0], model->place[1], model->place[2], model->place[3]);
    if (!i || differs(model->heading, model[-1].heading, 2)) CALL(UNIFORM2F, i32, f32, f32)(frame->heading, model->heading[0], model->heading[1]);
    if (!i || differs(model->paint, model[-1].paint, 3)) CALL(UNIFORM3F, i32, f32, f32, f32)(frame->paint, model->paint[0], model->paint[1], model->paint[2]);
    if (!i || model->fade != model[-1].fade) CALL(UNIFORM1F, i32, f32)(frame->fade, model->fade);
    if (!i || differs(model->glow, model[-1].glow, 4))
      CALL(UNIFORM4F, i32, f32, f32, f32, f32)(frame->glow, model->glow[0], model->glow[1], model->glow[2], model->glow[3]);
    if (model->array != bound) CALL(BIND_ARRAY, u32)(bound = model->array);
    CALL(DRAW_ELEMENTS, u32, i32, u32, const void *)(4, model->count, 0x1403, (const void *)0);
  }
  CALL(BIND_ARRAY, u32)(0);

  // The smooth picture into the texture. A tile-based GPU then never writes the large buffers to memory.
  static const u32 gone[2] = {0x8CE0, 0x8D00};
  CALL(BIND_FRAMEBUFFER, u32, u32)(0x8CA8, frame->scene);
  CALL(BIND_FRAMEBUFFER, u32, u32)(0x8CA9, frame->resolved);
  CALL(BLIT, i32, i32, i32, i32, i32, i32, i32, i32, u32, u32)(0, 0, frame->width, frame->height, 0, 0, frame->width, frame->height, 0x4000, 0x2600);
  CALL(INVALIDATE, u32, i32, const u32 *)(0x8CA8, 2, gone);
  CALL(BIND_FRAMEBUFFER, u32, u32)(0x8D40, 0);
}

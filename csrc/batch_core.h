/* cycles_batch: a resident Cycles scene that renders N environments x K cameras into one tiled
 * film with one path-tracing launch, and hands the passes back in GPU memory.
 *
 * The Python layer (cycles_batch.BatchRenderer) owns all policy: USD parsing, env grid layout,
 * camera conventions, tensor shapes. This class only exposes the Cycles operations it needs. */

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ccl {
class Session;
class Scene;
class Shader;
class Geometry;
class Object;
class Pass;
class DeviceQueue;
}  // namespace ccl

namespace cycles_batch {

/* Must be called once before BatchCore: directory containing lib/kernel_*.cubin.zst etc. */
void init_paths(const std::string &install_dir);

struct MaterialDesc {
  float base_color[3] = {0.8f, 0.8f, 0.8f};
  float roughness = 0.5f;
  float metallic = 0.0f;
  float opacity = 1.0f;
  float emission_color[3] = {0.0f, 0.0f, 0.0f};
  float emission_strength = 0.0f;
  float ior = 1.5f;
  std::string base_color_texture;
  std::string roughness_texture;
  std::string metallic_texture;
  std::string normal_texture;
  std::string opacity_texture;
  /* Channel of a packed ORM-style texture to read for roughness/metallic: -1 = luminance,
   * 0/1/2 = R/G/B. */
  int roughness_channel = -1;
  int metallic_channel = -1;
  float normal_strength = 1.0f;
  /* Tangent-space normal map convention: flip_v for DirectX-style maps (green = -V), as MDL's
   * flip_tangent_u/v. Cycles' normal map node expects OpenGL style. */
  bool normal_flip_u = false;
  bool normal_flip_v = false;
  /* Texture weight against the constant (OmniPBR's *_texture_influence):
   * value = lerp(constant, texture, influence). */
  float roughness_texture_influence = 1.0f;
  float metallic_texture_influence = 1.0f;
  /* UV transform applied before texture lookup: uv' = uv * scale + offset. */
  float uv_scale[2] = {1.0f, 1.0f};
  float uv_offset[2] = {0.0f, 0.0f};
};

struct TimingStats {
  double scene_update_ms = 0.0;
  double render_ms = 0.0;
  double readback_ms = 0.0;
  double denoise_ms = 0.0;
};

class BatchCore {
 public:
  /* device: "cuda" or "cpu". cuda_ordinal selects the CUDA device.
   * single_pass: one wavefront launch per render() instead of Cycles' "one sample, then the
   * rest". tuned_bvh: mesh BVHs with spatial splits and leaves of at most 2 triangles (Cycles'
   * defaults: no splits, 8), which trace faster. Both give the same images. */
  BatchCore(const std::string &device, int cuda_ordinal, int threads, bool single_pass = true,
            bool tuned_bvh = true);
  ~BatchCore();

  /* Film and sampling. Width/height are of the full tiled film. */
  void set_film(int width, int height);
  void set_samples(int spp);
  void set_seed(int seed);
  void set_max_bounces(int total, int diffuse, int glossy, int transmission, int transparent);
  void set_pixel_filter(float width_px); /* 0 disables jitter (one centered ray per sample). */
  void set_passes(const std::vector<std::string> &passes);

  /* Scene content. All ids are indices into the core's own tables. */
  int add_material(const MaterialDesc &desc);
  /* positions (V,3) float32, triangles (T,3) int32, optional normals (V,3), uvs per corner
   * (T*3,2), optional per-triangle material slot (T,) into material_ids. */
  int add_mesh(const float *positions,
               int64_t num_verts,
               const int32_t *triangles,
               int64_t num_tris,
               const float *normals,
               const float *corner_uvs,
               const int32_t *tri_material_slot,
               const std::vector<int> &material_ids,
               bool smooth);
  /* transform: row-major 3x4 object-to-world. env_id: environment for per-env isolation (tiles
   * whose camera has env id e >= 0 only see objects of env e and shared objects, env_id -1). */
  int add_object(int mesh_id,
                 const float *transform,
                 int pass_id,
                 uint32_t visibility_mask,
                 int env_id = -1);
  void set_object_visibility(int object_id, bool visible);
  void set_object_env(int object_id, int env_id);
  /* Bulk transform update: transforms (M,3,4) row-major for object ids. */
  void set_object_transforms(const int32_t *object_ids, const float *transforms, int64_t count);

  int add_light(const std::string &type,
                const float *transform,
                const float color[3],
                float strength,
                float size_u,
                float size_v,
                float spot_angle,
                bool cast_shadow,
                int env_id = -1);
  /* World background: color * strength (times an equirect HDRI if given). `ambient` is extra
   * uniform radiance seen only by diffuse bounces (occluded like an environment; not by camera,
   * glossy or transmission rays), like Isaac RTX's ambient light. */
  void set_background(const float color[3],
                      float strength,
                      const std::string &hdri_path,
                      const float ambient[3]);

  /* Tiled cameras. c2w: (T,3,4) row-major camera-to-world in Cycles camera space (+Z forward,
   * +Y up in raster-y-down space handled by intrinsics); rastertocamera: (T,4,4) row-major.
   * env_ids: (T,) environment each tile renders (-1: every object), or null for all -1. */
  void set_tiled_cameras(int tile_width,
                         int tile_height,
                         int tiles_x,
                         const float *c2w,
                         const float *rastertocamera,
                         const float *near_far,
                         int64_t num_tiles,
                         const int32_t *env_ids = nullptr);
  /* Regular single camera (for reference renders and tests). */
  void set_single_camera(const float *c2w, float fov_y_rad, float near_clip, float far_clip);

  /* Render all samples synchronously. */
  void render();

  /* Temporal accumulation support (kernel side: batch_pixel_* in kernel/geom/object.h).
   *
   * Per-pixel state of the next render(): ctrl and flags are device (host, on the CPU device)
   * addresses of film-sized uint32 arrays, 0 to disable. ctrl[p] = (start << 16) | count makes
   * pixel p take samples [start, start + count) of the render (set_samples must cover them), with
   * its data passes from its first sample. flags[p] gets BATCH_TOUCH_* bits OR-ed in when a ray of
   * the pixel hits an object whose last counted move is in a generation > moved_since_gen. */
  /* Hits on objects that moved after generation moved_since_gen set BATCH_TOUCH_* bits: in the
   * low byte if they moved after moving_since_gen too, else in the high byte. */
  void set_pixel_state(uint64_t ctrl,
                       uint64_t flags,
                       int moved_since_gen,
                       int moving_since_gen = -1,
                       float sharp_pdf = 10.0f,
                       uint32_t static_seed = 0);
  /* Scene BVH updates when only object transforms or visibility changed: refit the top-level
   * nodes in place for `limit` updates in a row, then build the top level again (0: build on
   * every update, as stock Cycles). */
  void set_bvh_refit_limit(int limit);
  /* Scale of the GPU wavefront (path states traced concurrently); before the first render(). */
  void set_wavefront_scale(float scale);
  /* Give path states only to the samples that pixels take (renders with set_pixel_state):
   * the wavefront then holds as many paths as without skipped samples. */
  void set_dense_paths(bool on);
  /* Ray refill: the closest and shadow intersection kernels are launched with only the blocks
   * that run at once, and their threads take paths until none is left: a thread that has
   * finished its ray takes the next one while the rest of its warp is still traversing. Stays
   * off with kernels that were built without it (KERNEL_FEATURES=all). Set it before the scene
   * is built (the renderer does): the kernels read triangles in leaf order, which the scene BVH
   * build makes if the option is on, so turned on later it waits for the next full build. */
  void set_ray_refill(bool on);
  bool ray_refill() const; /* whether it is in use */
  /* A subtree per env in the scene BVH's top level, and the ray refill kernels start a ray at
   * its env's subtree instead of at the root (at 256 envs the root is 8 levels above the first
   * node that tells an env's objects apart). The other kernels trace the same BVH from its
   * root. Needs set_ray_refill. A change takes effect at the next render, which builds the
   * scene BVH again. */
  void set_env_roots(bool on);
  bool env_roots() const;    /* whether the scene BVH has them */
  int env_groupings() const; /* times the top level was regrouped: at every full build */
  /* 8-wide tree: the ray refill kernels trace in a compressed 8-wide BVH (80-byte nodes, a
   * top level per env) that is built next to Cycles' BVH2, which every other kernel keeps
   * using. Needs set_ray_refill, and a scene of instanced triangle meshes (any other falls back
   * to the refill on the BVH2). A change takes effect at the next render, which builds the
   * scene BVH again. */
  void set_wide_bvh(int rays); /* 1 the shadow rays, 2 the closest-hit rays, 3 both, 0 off */
  int wide_bvh() const;        /* the rays traced in it now: 0 while the scene has no tree */
  /* Times the mesh trees were made and uploaded (as leaf_tris_builds), and the times the top
   * levels were built (with every full build of the scene BVH) and refitted (with its refits). */
  int wide_bvh_builds() const;
  int wide_bvh_top_builds() const;
  int wide_bvh_top_refits() const;
  /* Kernel launches whose work counter was checked (environment CYCLES_BATCH_REFILL_CHECK: every
   * path taken exactly once, or the render fails). */
  int ray_refill_checks() const;
  /* The lanes of a warp that branch off shadow rays together take their shadow path states with
   * one update of the counter, and get consecutive ones (CUDA; off: one update per path, and the
   * states of a warp's shadow paths are scattered). */
  void set_shadow_alloc(bool on);
  /* Compact the path states before the surface shading kernel runs on a sparse set of paths
   * (less than half of the states in use, as after most paths have left the scene), instead of
   * only when camera paths are added (GPU). */
  void set_compact_states(bool on);
  int shading_compactions() const; /* times that happened */
  /* Sample lights without the light tree while the scene has a single light and no emissive
   * material (there is nothing to choose then); off: always with the tree. */
  void set_light_tree_auto(bool on);
  bool light_tree() const; /* whether the last render() used the light tree */
  /* Whether the CUDA kernels have only the shader nodes and Principled BSDF layers that this
   * file's graphs use (scripts/build.sh, LEAN_SHADERS). */
  static bool lean_shaders();
  int bvh_refits() const; /* refits since the scene BVH was last built */
  /* Times the triangles in leaf order, which the ray refill kernels read, were made and uploaded:
   * at the first scene BVH build and at every one after a change of geometry or of the objects in
   * the tree, not at builds that only follow the refit limit. */
  int leaf_tris_builds() const;
  /* Transform changes up to this size (largest change of a 3x4 entry since the object's last
   * counted move) are rendered but do not count as moves: physics jitter of resting bodies. */
  void set_motion_epsilon(float eps);
  /* Generation counter: every change made after a render (a counted move, a scene change)
   * belongs to the generation following that render's. A film rendered at generation g has seen
   * every change of generations <= g. */
  int generation() const
  {
    return gen_;
  }
  /* Last generation with a change that affects every env: lights, background, objects added or
   * moved between envs, render settings. */
  int scene_change_generation() const
  {
    return scene_change_gen_;
  }
  /* Objects (ids, and their env ids, -1 = shared) whose last counted move is in a generation
   * > since_gen, i.e. the objects a render with moved_since_gen = since_gen flags. A caller keeps
   * the set it rendered with: an object moving now that was not in it (a motion onset) has an
   * unflagged earlier footprint, so its env's history must go. */
  void moved_objects(int since_gen, std::vector<int> &ids, std::vector<int> &envs) const;
  /* Env ids (-1: every env) whose objects were shown or hidden in a generation > since_gen. Kept
   * for 4096 generations: treat older films as stale. */
  std::vector<int> visibility_change_envs(int since_gen) const;

  /* Copy a pass of the full film into a caller-owned device (or host, on CPU device) buffer
   * of width*height*num_components floats. */
  void read_pass(const std::string &name, uint64_t dst_ptr, int num_components);

  /* Denoise a film with OIDN, in place on the device holding the buffers (CUDA device memory
   * when is_gpu(), host memory otherwise). color: width*height pixels with color_stride floats per
   * pixel (RGB in the first 3); albedo/normal: float3 or 0 to omit; output: float3. */
  void denoise(uint64_t color,
               int color_stride,
               uint64_t albedo,
               uint64_t normal,
               uint64_t output,
               int width,
               int height,
               const std::string &quality);

  int width() const
  {
    return width_;
  }
  int height() const
  {
    return height_;
  }
  bool is_gpu() const
  {
    return is_gpu_;
  }
  std::string device_description() const;
  TimingStats last_timing() const
  {
    return timing_;
  }

 private:
  ccl::Shader *build_shader(const MaterialDesc &desc);
  void rebuild_scene_bvh();
  void update_light_tree();
  void check_lean_shaders() const;

  std::unique_ptr<ccl::Session> session_;
  ccl::Scene *scene_ = nullptr;
  std::unique_ptr<ccl::DeviceQueue> queue_;
  bool is_gpu_ = false;
  int width_ = 0;
  int height_ = 0;
  int samples_ = 16;
  bool session_started_ = false;

  std::vector<ccl::Shader *> materials_;
  std::vector<ccl::Geometry *> meshes_;
  std::vector<ccl::Object *> objects_;
  std::vector<uint32_t> object_visibility_;
  ccl::Shader *background_shader_ = nullptr;
  ccl::Shader *light_shader_ = nullptr;
  ccl::Object *background_light_object_ = nullptr;
  int num_lights_ = 0;             /* add_light() calls and the background light */
  int num_emissive_materials_ = 0; /* materials that can turn meshes into lights */
  bool light_tree_auto_ = false;

  TimingStats timing_;

  /* Temporal accumulation bookkeeping, per entry of objects_. */
  int change_generation(); /* generation of a change made now */
  void mark_scene_change();
  int gen_ = 1;
  bool gen_open_ = false;
  int scene_change_gen_ = 1;
  float motion_eps_ = 1e-5f;
  std::vector<std::array<float, 12>> ref_tfm_; /* transform at the last counted move */
  std::vector<int> last_move_gen_;             /* 0: never moved */
  std::vector<std::pair<int, int>> visibility_changes_; /* (generation, env id) */

  int cuda_ordinal_ = 0;
  void *oidn_device_ = nullptr;
  void *oidn_filter_ = nullptr;
};

}  // namespace cycles_batch

#include "batch_core.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

/* Complete node types must be visible before headers whose inline NODE_SOCKET_API setters take
 * pointers to them (Background::set_shader, Object::set_geometry, ...). Otherwise the pointer
 * argument silently binds to Node::set(const SocketType &, bool). */
#include "scene/geometry.h"
#include "scene/mesh.h"
#include "scene/shader.h"

#include "device/device.h"
#include "device/queue.h"
#include "integrator/pass_accessor_cpu.h"
#include "integrator/pass_accessor_gpu.h"
#include "integrator/path_trace.h"
#include "integrator/path_trace_work.h"
#include "scene/background.h"
#include "scene/camera.h"
#include "scene/film.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/pass.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "session/buffers.h"
#include "session/session.h"
#include "util/log.h"
#include "util/path.h"
#include "util/transform.h"

#include <OpenImageDenoise/oidn.h>

using namespace ccl;

namespace cycles_batch {

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0)
{
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::array<float, 12> rowmajor_3x4(const float *m)
{
  std::array<float, 12> a;
  std::copy_n(m, 12, a.begin());
  return a;
}

float max_abs_diff(const std::array<float, 12> &a, const float *b)
{
  float d = 0.0f;
  for (int i = 0; i < 12; i++) {
    d = std::max(d, std::fabs(a[i] - b[i]));
  }
  return d;
}

Transform transform_from_rowmajor_3x4(const float *m)
{
  Transform t;
  t.x = make_float4(m[0], m[1], m[2], m[3]);
  t.y = make_float4(m[4], m[5], m[6], m[7]);
  t.z = make_float4(m[8], m[9], m[10], m[11]);
  return t;
}

ProjectionTransform projection_from_rowmajor_4x4(const float *m)
{
  ProjectionTransform p;
  p.x = make_float4(m[0], m[1], m[2], m[3]);
  p.y = make_float4(m[4], m[5], m[6], m[7]);
  p.z = make_float4(m[8], m[9], m[10], m[11]);
  p.w = make_float4(m[12], m[13], m[14], m[15]);
  return p;
}

struct PassSpec {
  const char *name;
  PassType type;
  int components;
};

/* Names exposed to Python. Data passes (depth, position, normal, object id) are first-hit values;
 * "albedo" and "denoise_normal" are the denoiser guide passes. */
const PassSpec kPassSpecs[] = {
    {"combined", PASS_COMBINED, 4},
    {"depth", PASS_DEPTH, 1},
    {"position", PASS_POSITION, 3},
    {"normal", PASS_NORMAL, 3},
    {"object_id", PASS_OBJECT_ID, 1},
    {"albedo", PASS_DENOISING_ALBEDO, 3},
    {"denoise_normal", PASS_DENOISING_NORMAL, 3},
    {"diffuse_color", PASS_DIFFUSE_COLOR, 3},
};

const PassSpec *find_pass_spec(const std::string &name)
{
  for (const PassSpec &spec : kPassSpecs) {
    if (name == spec.name) {
      return &spec;
    }
  }
  return nullptr;
}

ShaderOutput *image_output(ShaderGraph *graph,
                           const std::string &path,
                           bool srgb,
                           ShaderOutput *uv,
                           const char *output = "Color")
{
  ImageTextureNode *tex = graph->create_node<ImageTextureNode>();
  tex->set_filename(ustring(path));
  tex->set_colorspace(srgb ? u_colorspace_srgb : u_colorspace_data);
  if (uv) {
    graph->connect(uv, tex->input("Vector"));
  }
  return tex->output(output);
}

/* Float output from a texture: luminance (channel < 0) or one RGB channel. */
ShaderOutput *image_scalar_output(ShaderGraph *graph,
                                  const std::string &path,
                                  int channel,
                                  ShaderOutput *uv)
{
  ShaderOutput *color = image_output(graph, path, false, uv);
  if (channel < 0) {
    return color; /* Implicit color->float conversion. */
  }
  SeparateColorNode *sep = graph->create_node<SeparateColorNode>();
  graph->connect(color, sep->input("Color"));
  static const char *names[3] = {"Red", "Green", "Blue"};
  return sep->output(names[channel > 2 ? 2 : channel]);
}

}  // namespace

void init_paths(const std::string &install_dir)
{
  static bool initialized = false;
  if (!initialized) {
    log_init(nullptr);
    if (const char *level = getenv("CYCLES_BATCH_LOG_LEVEL")) {
      log_level_set(std::string(level));
    }
    initialized = true;
  }
  path_init(install_dir);
}

BatchCore::BatchCore(
    const std::string &device, int cuda_ordinal, int threads, bool single_pass, bool tuned_bvh)
{
  SessionParams session_params;
  SceneParams scene_params;

  vector<DeviceInfo> devices;
  if (device == "cpu") {
    devices = Device::available_devices(DEVICE_MASK_CPU);
  }
  else if (device == "cuda") {
    devices = Device::available_devices(DEVICE_MASK_CUDA);
  }
  else {
    throw std::invalid_argument("device must be 'cuda' or 'cpu', got '" + device + "'");
  }
  if (devices.empty()) {
    throw std::runtime_error("no Cycles " + device + " device available");
  }
  DeviceInfo chosen = devices[0];
  if (device == "cuda") {
    bool found = false;
    for (const DeviceInfo &info : devices) {
      if (info.num == cuda_ordinal) {
        chosen = info;
        found = true;
        break;
      }
    }
    if (!found) {
      throw std::runtime_error("CUDA device ordinal " + std::to_string(cuda_ordinal) +
                               " not found by Cycles");
    }
  }
  is_gpu_ = (chosen.type != DEVICE_CPU);
  cuda_ordinal_ = is_gpu_ ? chosen.num : 0;

  session_params.device = chosen;
  session_params.background = true;
  session_params.headless = true;
  session_params.use_auto_tile = false; /* Whole film stays resident on the device. */
  session_params.use_resolution_divider = false;
  /* One wavefront launch per frame instead of Cycles' own schedule (one sample, then the rest). */
  session_params.batch_single_pass = single_pass;
  session_params.threads = threads;
  session_params.samples = samples_;
  session_params.shadingsystem = SHADINGSYSTEM_SVM;

  scene_params.shadingsystem = SHADINGSYSTEM_SVM;
  /* Dynamic BVH: per-step transform changes refit/rebuild only the top level, and meshes are
   * never baked into world space. */
  scene_params.bvh_type = BVH_TYPE_DYNAMIC;
  /* Meshes are built once and traced every frame: spend the build time on a better tree. Spatial
   * splits and small leaves cut path tracing time by 13 % on the SimReady benchmark scene (H200);
   * the top level is unaffected (Cycles never splits it, and its leaves are single instances). */
  if (tuned_bvh) {
    scene_params.use_bvh_spatial_split = true;
    scene_params.batch_max_triangle_leaf_size = 2;
  }

  session_ = std::make_unique<Session>(session_params, scene_params);
  scene_ = session_->scene.get();

  if (is_gpu_) {
    queue_ = session_->device->gpu_queue_create();
    if (!queue_) {
      throw std::runtime_error("failed to create Cycles GPU queue");
    }
  }

  Integrator *integrator = scene_->integrator;
  integrator->set_use_adaptive_sampling(false);
  integrator->set_use_denoise(false);
  integrator->set_aa_samples(samples_);

  set_passes({"combined"});
}

BatchCore::~BatchCore()
{
  if (oidn_filter_) {
    oidnReleaseFilter((OIDNFilter)oidn_filter_);
  }
  if (oidn_device_) {
    oidnReleaseDevice((OIDNDevice)oidn_device_);
  }
  queue_.reset();
  session_.reset();
}

std::string BatchCore::device_description() const
{
  return session_->params.device.description;
}

void BatchCore::set_film(int width, int height)
{
  const thread_scoped_lock lock(scene_->mutex);
  width_ = width;
  height_ = height;
  Camera *cam = scene_->camera;
  cam->set_full_width(width);
  cam->set_full_height(height);
  cam->compute_auto_viewplane();
  cam->need_flags_update = true;
  cam->need_device_update = true;
}

void BatchCore::set_samples(int spp)
{
  const thread_scoped_lock lock(scene_->mutex);
  samples_ = spp;
  scene_->integrator->set_aa_samples(spp);
}

void BatchCore::set_seed(int seed)
{
  const thread_scoped_lock lock(scene_->mutex);
  scene_->integrator->set_seed(seed);
}

void BatchCore::set_max_bounces(
    int total, int diffuse, int glossy, int transmission, int transparent)
{
  const thread_scoped_lock lock(scene_->mutex);
  mark_scene_change();
  Integrator *integrator = scene_->integrator;
  integrator->set_max_bounce(total);
  integrator->set_max_diffuse_bounce(diffuse);
  integrator->set_max_glossy_bounce(glossy);
  integrator->set_max_transmission_bounce(transmission);
  integrator->set_transparent_max_bounce(transparent);
}

void BatchCore::set_pixel_filter(float width_px)
{
  const thread_scoped_lock lock(scene_->mutex);
  mark_scene_change();
  /* Integrator::use_pixel_jitter is NOT pixel filtering: it shifts every sample of a frame by
   * the same random sub-pixel offset (for temporal upscalers). Keep it off and let the film's
   * filter table importance-sample positions within the pixel; sample 0 is the pixel center
   * (x + 0.5, y + 0.5), which is also what the data passes (depth, ids) record. */
  scene_->integrator->set_use_pixel_jitter(false);
  if (width_px <= 0.0f) {
    /* Negligible box filter: every sample is (within 1e-3 px) the pixel-center ray. */
    scene_->film->set_filter_type(FILTER_BOX);
    scene_->film->set_filter_width(1e-3f);
  }
  else {
    scene_->film->set_filter_type(FILTER_BLACKMAN_HARRIS);
    scene_->film->set_filter_width(width_px);
  }
  scene_->film->tag_modified();
}

void BatchCore::set_passes(const std::vector<std::string> &passes)
{
  const thread_scoped_lock lock(scene_->mutex);
  mark_scene_change();

  /* Drop existing passes. */
  vector<Pass *> old;
  for (Pass *p : scene_->passes) {
    old.push_back(p);
  }
  for (Pass *p : old) {
    scene_->delete_node(p);
  }

  bool have_combined = false;
  for (const std::string &name : passes) {
    const PassSpec *spec = find_pass_spec(name);
    if (!spec) {
      throw std::invalid_argument("unknown pass '" + name + "'");
    }
    Pass *pass = scene_->create_node<Pass>();
    pass->set_name(ustring(spec->name));
    pass->set_type(spec->type);
    pass->set_mode(PassMode::NOISY);
    have_combined |= (spec->type == PASS_COMBINED);
  }
  if (!have_combined) {
    /* Cycles requires a combined pass to exist. */
    Pass *pass = scene_->create_node<Pass>();
    pass->set_name(ustring("combined"));
    pass->set_type(PASS_COMBINED);
  }
  scene_->film->tag_modified();
}

Shader *BatchCore::build_shader(const MaterialDesc &d)
{
  unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
  PrincipledBsdfNode *bsdf = graph->create_node<PrincipledBsdfNode>();
  bsdf->set_base_color(make_float3(d.base_color[0], d.base_color[1], d.base_color[2]));
  bsdf->set_roughness(d.roughness);
  bsdf->set_metallic(d.metallic);
  bsdf->set_alpha(d.opacity);
  bsdf->set_ior(d.ior);
  bsdf->set_emission_color(
      make_float3(d.emission_color[0], d.emission_color[1], d.emission_color[2]));
  bsdf->set_emission_strength(d.emission_strength);
  if (d.emission_strength > 0.0f &&
      (d.emission_color[0] > 0.0f || d.emission_color[1] > 0.0f || d.emission_color[2] > 0.0f))
  {
    num_emissive_materials_++;
  }

  const bool any_texture = !d.base_color_texture.empty() || !d.roughness_texture.empty() ||
                           !d.metallic_texture.empty() || !d.normal_texture.empty() ||
                           !d.opacity_texture.empty();
  ShaderOutput *uv = nullptr;
  if (any_texture && (d.uv_scale[0] != 1.0f || d.uv_scale[1] != 1.0f || d.uv_offset[0] != 0.0f ||
                      d.uv_offset[1] != 0.0f))
  {
    UVMapNode *uvmap = graph->create_node<UVMapNode>();
    VectorMathNode *mul = graph->create_node<VectorMathNode>();
    mul->set_math_type(NODE_VECTOR_MATH_MULTIPLY_ADD);
    graph->connect(uvmap->output("UV"), mul->input("Vector1"));
    mul->set_vector2(make_float3(d.uv_scale[0], d.uv_scale[1], 1.0f));
    mul->set_vector3(make_float3(d.uv_offset[0], d.uv_offset[1], 0.0f));
    uv = mul->output("Vector");
  }

  if (!d.base_color_texture.empty()) {
    ShaderOutput *color = image_output(graph.get(), d.base_color_texture, true, uv);
    /* OmniPBR multiplies the texture by diffuse_color_constant only when "tint" is used; we
     * follow the common case and use the texture directly unless the constant is not white. */
    if (d.base_color[0] != 1.0f || d.base_color[1] != 1.0f || d.base_color[2] != 1.0f) {
      MixNode *mix = graph->create_node<MixNode>();
      mix->set_mix_type(NODE_MIX_MUL);
      mix->set_fac(1.0f);
      graph->connect(color, mix->input("Color1"));
      mix->set_color2(make_float3(d.base_color[0], d.base_color[1], d.base_color[2]));
      color = mix->output("Color");
    }
    graph->connect(color, bsdf->input("Base Color"));
  }
  /* lerp(constant, texture, influence) = texture * influence + constant * (1 - influence). */
  auto weighted = [&](ShaderOutput *tex, float constant, float influence) -> ShaderOutput * {
    if (influence >= 1.0f) {
      return tex;
    }
    MathNode *mad = graph->create_node<MathNode>();
    mad->set_math_type(NODE_MATH_MULTIPLY_ADD);
    graph->connect(tex, mad->input("Value1"));
    mad->set_value2(influence);
    mad->set_value3(constant * (1.0f - influence));
    return mad->output("Value");
  };
  if (!d.roughness_texture.empty() && d.roughness_texture_influence > 0.0f) {
    graph->connect(
        weighted(image_scalar_output(graph.get(), d.roughness_texture, d.roughness_channel, uv),
                 d.roughness,
                 d.roughness_texture_influence),
        bsdf->input("Roughness"));
  }
  if (!d.metallic_texture.empty() && d.metallic_texture_influence > 0.0f) {
    graph->connect(
        weighted(image_scalar_output(graph.get(), d.metallic_texture, d.metallic_channel, uv),
                 d.metallic,
                 d.metallic_texture_influence),
        bsdf->input("Metallic"));
  }
  if (!d.opacity_texture.empty()) {
    graph->connect(image_scalar_output(graph.get(), d.opacity_texture, -1, uv),
                   bsdf->input("Alpha"));
  }
  if (!d.normal_texture.empty()) {
    NormalMapNode *nmap = graph->create_node<NormalMapNode>();
    nmap->set_space(NODE_NORMAL_MAP_TANGENT);
    nmap->set_strength(d.normal_strength);
    ShaderOutput *ncolor = image_output(graph.get(), d.normal_texture, false, uv);
    if (d.normal_flip_u || d.normal_flip_v) {
      /* c' = c * scale + offset with scale -1 / offset 1 on the flipped channels: 1 - c. */
      VectorMathNode *flip = graph->create_node<VectorMathNode>();
      flip->set_math_type(NODE_VECTOR_MATH_MULTIPLY_ADD);
      graph->connect(ncolor, flip->input("Vector1"));
      flip->set_vector2(
          make_float3(d.normal_flip_u ? -1.0f : 1.0f, d.normal_flip_v ? -1.0f : 1.0f, 1.0f));
      flip->set_vector3(
          make_float3(d.normal_flip_u ? 1.0f : 0.0f, d.normal_flip_v ? 1.0f : 0.0f, 0.0f));
      ncolor = flip->output("Vector");
    }
    graph->connect(ncolor, nmap->input("Color"));
    graph->connect(nmap->output("Normal"), bsdf->input("Normal"));
  }

  graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

  Shader *shader = scene_->create_node<Shader>();
  shader->set_graph(std::move(graph));
  shader->tag_update(scene_);
  return shader;
}

int BatchCore::add_material(const MaterialDesc &desc)
{
  const thread_scoped_lock lock(scene_->mutex);
  materials_.push_back(build_shader(desc));
  return (int)materials_.size() - 1;
}

int BatchCore::add_mesh(const float *positions,
                        int64_t num_verts,
                        const int32_t *triangles,
                        int64_t num_tris,
                        const float *normals,
                        const float *corner_uvs,
                        const int32_t *tri_material_slot,
                        const std::vector<int> &material_ids,
                        bool smooth)
{
  const thread_scoped_lock lock(scene_->mutex);

  Mesh *mesh = scene_->create_node<Mesh>();

  array<Node *> used_shaders;
  if (material_ids.empty()) {
    used_shaders.push_back_slow(scene_->default_surface);
  }
  for (int id : material_ids) {
    if (id < 0 || id >= (int)materials_.size()) {
      throw std::out_of_range("material id out of range");
    }
    used_shaders.push_back_slow(materials_[id]);
  }
  mesh->set_used_shaders(used_shaders);

  mesh->resize_mesh((int)num_verts, (size_t)num_tris);
  packed_float3 *P = mesh->get_position_for_write();
  for (int64_t i = 0; i < num_verts; i++) {
    P[i] = make_float3(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]);
  }
  int *tri = mesh->get_triangles().data();
  for (int64_t i = 0; i < num_tris * 3; i++) {
    const int v = triangles[i];
    if (v < 0 || v >= num_verts) {
      throw std::out_of_range("triangle index out of range");
    }
    tri[i] = v;
  }
  const int num_slots = std::max(1, (int)material_ids.size());
  int *shader = mesh->get_shader().data();
  bool *sm = mesh->get_smooth().data();
  for (int64_t i = 0; i < num_tris; i++) {
    int slot = tri_material_slot ? tri_material_slot[i] : 0;
    if (slot < 0 || slot >= num_slots) {
      slot = 0;
    }
    shader[i] = slot;
    sm[i] = smooth;
  }
  mesh->tag_triangles_modified();
  mesh->tag_shader_modified();
  mesh->tag_smooth_modified();

  if (normals) {
    Attribute *attr = mesh->attributes.add(ATTR_STD_VERTEX_NORMAL);
    packed_normal *N = attr->data_for_write<packed_normal>();
    for (int64_t i = 0; i < num_verts; i++) {
      N[i] = packed_normal(make_float3(normals[3 * i], normals[3 * i + 1], normals[3 * i + 2]));
    }
  }
  if (corner_uvs) {
    Attribute *attr = mesh->attributes.add(ATTR_STD_UV, ustring("UVMap"));
    float2 *uv = attr->data_for_write<float2>();
    for (int64_t i = 0; i < num_tris * 3; i++) {
      uv[i] = make_float2(corner_uvs[2 * i], corner_uvs[2 * i + 1]);
    }
    /* Tangents are needed for tangent-space normal maps. */
    mesh->attributes.add(ATTR_STD_UV_TANGENT, ustring("UVMap.tangent"));
    mesh->attributes.add(ATTR_STD_UV_TANGENT_SIGN, ustring("UVMap.tangent_sign"));
  }

  meshes_.push_back(mesh);
  return (int)meshes_.size() - 1;
}

int BatchCore::add_object(int mesh_id,
                          const float *transform,
                          int pass_id,
                          uint32_t visibility_mask,
                          int env_id)
{
  const thread_scoped_lock lock(scene_->mutex);
  if (mesh_id < 0 || mesh_id >= (int)meshes_.size()) {
    throw std::out_of_range("mesh id out of range");
  }
  Object *object = scene_->create_node<Object>();
  object->set_geometry(meshes_[mesh_id]);
  object->set_tfm(transform_from_rowmajor_3x4(transform));
  object->set_pass_id(pass_id);
  const uint32_t vis = visibility_mask ? visibility_mask : PATH_RAY_VISIBILITY_ALL;
  object->set_visibility(vis);
  object->set_env_id(env_id < 0 ? -1 : env_id);
  objects_.push_back(object);
  object_visibility_.push_back(vis);
  ref_tfm_.push_back(rowmajor_3x4(transform));
  last_move_gen_.push_back(0);
  mark_scene_change();
  return (int)objects_.size() - 1;
}

void BatchCore::set_object_visibility(int object_id, bool visible)
{
  const thread_scoped_lock lock(scene_->mutex);
  Object *object = objects_.at(object_id);
  const uint32_t vis = visible ? object_visibility_[object_id] : 0;
  if (object->get_visibility() != vis) {
    /* Its old footprint was never flagged: drop its env's history. */
    visibility_changes_.emplace_back(change_generation(), object->get_env_id());
  }
  object->set_visibility(vis);
  object->tag_update(scene_);
}

void BatchCore::set_object_env(int object_id, int env_id)
{
  const thread_scoped_lock lock(scene_->mutex);
  Object *object = objects_.at(object_id);
  if (object->get_env_id() != (env_id < 0 ? -1 : env_id)) {
    mark_scene_change();
  }
  object->set_env_id(env_id < 0 ? -1 : env_id);
  if (object->is_modified()) {
    object->tag_update(scene_);
  }
}

void BatchCore::set_object_transforms(const int32_t *object_ids,
                                      const float *transforms,
                                      int64_t count)
{
  const thread_scoped_lock lock(scene_->mutex);
  const int num_objects = (int)objects_.size();
  for (int64_t i = 0; i < count; i++) {
    const int id = object_ids[i];
    if (id < 0 || id >= num_objects) {
      throw std::out_of_range("object id out of range");
    }
    Object *object = objects_[id];
    const float *tf = transforms + 12 * i;
    object->set_tfm(transform_from_rowmajor_3x4(tf));
    /* Temporal accumulation: count moves beyond the epsilon, measured from the transform at the
     * last counted move so slow drift is counted once it adds up. */
    if (max_abs_diff(ref_tfm_[id], tf) > motion_eps_) {
      const int gen = change_generation();
      if (object->get_geometry() && object->get_geometry()->is_light()) {
        mark_scene_change(); /* moved lights change every env's lighting */
      }
      last_move_gen_[id] = gen;
      ref_tfm_[id] = rowmajor_3x4(tf);
      object->set_moved_gen(gen);
    }
    if (object->is_modified()) {
      object->tag_update(scene_);
    }
  }
}

int BatchCore::add_light(const std::string &type,
                         const float *transform,
                         const float color[3],
                         float strength,
                         float size_u,
                         float size_v,
                         float spot_angle,
                         bool cast_shadow,
                         int env_id)
{
  const thread_scoped_lock lock(scene_->mutex);
  Light *light = nullptr;
  if (type == "sun" || type == "distant") {
    SunLight *sun = scene_->create_node<SunLight>();
    sun->set_angle(size_u);
    light = sun;
  }
  else if (type == "point" || type == "sphere") {
    PointLight *point = scene_->create_node<PointLight>();
    point->set_radius(size_u);
    point->set_is_sphere(type == "sphere");
    light = point;
  }
  else if (type == "spot") {
    SpotLight *spot = scene_->create_node<SpotLight>();
    spot->set_radius(size_u);
    spot->set_angle(spot_angle);
    light = spot;
  }
  else if (type == "rect" || type == "disk") {
    AreaLight *area = scene_->create_node<AreaLight>();
    area->set_sizeu(size_u);
    area->set_sizev(size_v);
    area->set_ellipse(type == "disk");
    light = area;
  }
  else {
    throw std::invalid_argument("unknown light type '" + type + "'");
  }
  light->set_strength(make_float3(color[0], color[1], color[2]) * strength);
  light->set_cast_shadow(cast_shadow);
  num_lights_++;
  mark_scene_change();

  if (!light_shader_) {
    /* Unit white emission: the light's strength socket sets its power. (Cycles' default light
     * shader has zero strength.) */
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    EmissionNode *emission = graph->create_node<EmissionNode>();
    emission->set_color(one_float3());
    emission->set_strength(1.0f);
    graph->connect(emission->output("Emission"), graph->output()->input("Surface"));
    light_shader_ = scene_->create_node<Shader>();
    light_shader_->set_graph(std::move(graph));
    light_shader_->tag_update(scene_);
  }
  array<Node *> used_shaders;
  used_shaders.push_back_slow(light_shader_);
  light->set_used_shaders(used_shaders);

  Object *object = scene_->create_node<Object>();
  object->set_geometry(light);
  object->set_tfm(transform_from_rowmajor_3x4(transform));
  object->set_visibility(PATH_RAY_VISIBILITY_ALL & ~PATH_RAY_VISIBILITY_CAMERA);
  object->set_env_id(env_id < 0 ? -1 : env_id);
  objects_.push_back(object);
  object_visibility_.push_back(object->get_visibility());
  ref_tfm_.push_back(rowmajor_3x4(transform));
  last_move_gen_.push_back(0);
  return (int)objects_.size() - 1;
}

void BatchCore::set_background(const float color[3],
                               float strength,
                               const std::string &hdri_path,
                               const float ambient[3])
{
  const thread_scoped_lock lock(scene_->mutex);
  mark_scene_change();

  unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
  BackgroundNode *bg = graph->create_node<BackgroundNode>();
  bg->set_color(make_float3(color[0], color[1], color[2]));
  bg->set_strength(strength);
  if (!hdri_path.empty()) {
    EnvironmentTextureNode *env = graph->create_node<EnvironmentTextureNode>();
    env->set_filename(ustring(hdri_path));
    env->set_colorspace(u_colorspace_data);
    MixNode *mix = graph->create_node<MixNode>();
    mix->set_mix_type(NODE_MIX_MUL);
    mix->set_fac(1.0f);
    graph->connect(env->output("Color"), mix->input("Color1"));
    mix->set_color2(make_float3(color[0], color[1], color[2]));
    graph->connect(mix->output("Color"), bg->input("Color"));
  }
  if (ambient[0] > 0.0f || ambient[1] > 0.0f || ambient[2] > 0.0f) {
    /* Diffuse bounces see background + ambient; camera, glossy and transmission rays see the
     * background alone (Isaac RTX's ambient light lights diffuse surfaces only). With an HDRI
     * background light, its MIS weights slightly under-count the ambient part. */
    BackgroundNode *amb = graph->create_node<BackgroundNode>();
    amb->set_color(make_float3(ambient[0], ambient[1], ambient[2]));
    amb->set_strength(1.0f);
    AddClosureNode *add = graph->create_node<AddClosureNode>();
    graph->connect(bg->output("Background"), add->input("Closure1"));
    graph->connect(amb->output("Background"), add->input("Closure2"));
    LightPathNode *path = graph->create_node<LightPathNode>();
    MixClosureNode *mix = graph->create_node<MixClosureNode>();
    graph->connect(path->output("Is Diffuse Ray"), mix->input("Fac"));
    graph->connect(bg->output("Background"), mix->input("Closure1"));
    graph->connect(add->output("Closure"), mix->input("Closure2"));
    graph->connect(mix->output("Closure"), graph->output()->input("Surface"));
  }
  else {
    graph->connect(bg->output("Background"), graph->output()->input("Surface"));
  }

  if (!background_shader_) {
    background_shader_ = scene_->create_node<Shader>();
  }
  background_shader_->set_graph(std::move(graph));
  background_shader_->tag_update(scene_);
  scene_->background->set_shader(background_shader_);
  scene_->background->tag_update(scene_);

  /* Importance-sample the environment (only worth it for an HDRI). */
  if (!hdri_path.empty() && !background_light_object_) {
    BackgroundLight *light = scene_->create_node<BackgroundLight>();
    light->set_use_mis(true); /* Cycles enables a background light only with MIS on */
    array<Node *> used_shaders;
    used_shaders.push_back_slow(background_shader_);
    light->set_used_shaders(used_shaders);
    background_light_object_ = scene_->create_node<Object>();
    background_light_object_->set_geometry(light);
    num_lights_++;
  }
}

void BatchCore::set_tiled_cameras(int tile_width,
                                  int tile_height,
                                  int tiles_x,
                                  const float *c2w,
                                  const float *rastertocamera,
                                  const float *near_far,
                                  int64_t num_tiles,
                                  const int32_t *env_ids)
{
  const thread_scoped_lock lock(scene_->mutex);
  if (num_tiles > 0) {
    const int tiles_y = (int)((num_tiles + tiles_x - 1) / tiles_x);
    if (tile_width * tiles_x > width_ || tile_height * tiles_y > height_) {
      throw std::invalid_argument("tile grid does not fit in the film; call set_film first");
    }
  }
  std::vector<KernelTiledCamera> cams((size_t)num_tiles);
  for (int64_t i = 0; i < num_tiles; i++) {
    KernelTiledCamera &k = cams[i];
    k.cameratoworld = transform_from_rowmajor_3x4(c2w + 12 * i);
    k.worldtocamera = transform_inverse(k.cameratoworld);
    k.rastertocamera = projection_from_rowmajor_4x4(rastertocamera + 16 * i);
    k.nearclip = near_far[2 * i];
    k.cliplength = near_far[2 * i + 1] - near_far[2 * i];
    k.env_id = (env_ids && env_ids[i] >= 0) ? env_ids[i] : -1;
    k.pad1 = 0.0f;
  }
  scene_->camera->set_tiled_cameras(
      tile_width, tile_height, tiles_x, cams.data(), (size_t)num_tiles);
}

void BatchCore::set_single_camera(const float *c2w, float fov_y_rad, float near_clip, float far_clip)
{
  const thread_scoped_lock lock(scene_->mutex);
  Camera *cam = scene_->camera;
  cam->set_tiled_cameras(0, 0, 0, nullptr, 0);
  cam->set_camera_type(CAMERA_PERSPECTIVE);
  /* Cycles' perspective fov is along the larger image dimension. */
  float fov = fov_y_rad;
  if (width_ > height_) {
    fov = 2.0f * atanf(tanf(0.5f * fov_y_rad) * (float)width_ / (float)height_);
  }
  cam->set_fov(fov);
  cam->set_nearclip(near_clip);
  cam->set_farclip(far_clip);
  cam->set_matrix(transform_from_rowmajor_3x4(c2w));
  cam->compute_auto_viewplane();
  cam->need_flags_update = true;
  cam->need_device_update = true;
}

void BatchCore::render()
{
  if (width_ <= 0 || height_ <= 0) {
    throw std::runtime_error("set_film() must be called before render()");
  }
  const auto t0 = Clock::now();
  /* Changes made from here on belong to the next generation. */
  gen_open_ = false;

  BufferParams buffer_params;
  buffer_params.width = width_;
  buffer_params.height = height_;
  buffer_params.full_width = width_;
  buffer_params.full_height = height_;

  SessionParams params = session_->params;
  params.samples = samples_;

  update_light_tree();
  const bool shaders_changed = scene_->shader_manager->need_update();

  session_->reset(params, buffer_params);
  session_->start();
  session_->wait();
  session_started_ = true;

  timing_.render_ms = ms_since(t0);
  timing_.scene_update_ms = 0.0;

  string status, substatus;
  session_->progress.get_status(status, substatus);
  if (session_->progress.get_error()) {
    throw std::runtime_error("Cycles render failed: " + session_->progress.get_error_message());
  }

#ifdef CYCLES_BATCH_KERNEL_FEATURES
  /* The CUDA kernels are built without the features cycles_batch does not use (scripts/build.sh).
   * A scene that needs one would render wrong without any other sign. */
  const uint64_t compiled_out = (KERNEL_FEATURE_OBJECT_MOTION | KERNEL_FEATURE_HAIR |
                                 KERNEL_FEATURE_POINTCLOUD | KERNEL_FEATURE_VOLUME |
                                 KERNEL_FEATURE_TRANSPARENT | KERNEL_FEATURE_SUBSURFACE |
                                 KERNEL_FEATURE_SHADOW_CATCHER | KERNEL_FEATURE_DENOISING |
                                 KERNEL_FEATURE_AO | KERNEL_FEATURE_MNEE |
                                 KERNEL_FEATURE_PATH_GUIDING | KERNEL_FEATURE_NODE_PRINCIPLED_HAIR |
                                 KERNEL_FEATURE_LIGHT_LINKING | KERNEL_FEATURE_SHADOW_LINKING |
                                 KERNEL_FEATURE_GSPLATS) &
                                ~uint64_t(CYCLES_BATCH_KERNEL_FEATURES);
  const uint64_t missing = scene_->dscene.data.kernel_features & compiled_out;
  if (is_gpu_ && missing) {
    throw std::runtime_error("the scene needs Cycles kernel features (mask " +
                             std::to_string(missing) +
                             ") that the CUDA kernels were built without; rebuild with "
                             "KERNEL_FEATURES=all scripts/build.sh");
  }
#endif
  if (shaders_changed && is_gpu_) {
    check_lean_shaders();
  }
}

void BatchCore::update_light_tree()
{
  /* The light tree picks a light by its importance for the shading point. With one light there
   * is nothing to pick, the image is the same without the tree, and walking it cost 7% of the
   * surface shading time (H200). Emissive meshes are lights too, one per triangle. */
  const bool use_tree = !light_tree_auto_ || num_lights_ > 1 || num_emissive_materials_ > 0;
  Integrator *integrator = scene_->integrator;
  if (integrator->get_use_light_tree() != use_tree) {
    const thread_scoped_lock lock(scene_->mutex);
    integrator->set_use_light_tree(use_tree);
    /* The light manager makes the tree or the distribution, see Integrator::device_update(). */
    scene_->light_manager->tag_update(scene_, LightManager::UPDATE_ALL);
  }
}

void BatchCore::set_light_tree_auto(bool on)
{
  light_tree_auto_ = on;
}

bool BatchCore::light_tree() const
{
  return scene_->integrator->get_use_light_tree();
}

bool BatchCore::lean_shaders()
{
#ifdef CYCLES_BATCH_LEAN_SHADERS
  return true;
#else
  return false;
#endif
}

void BatchCore::check_lean_shaders() const
{
#ifdef CYCLES_BATCH_LEAN_SHADERS
  /* The CUDA kernels have only the shader nodes of batch_lean_svm_node() and the Principled
   * BSDF without the layers that build_shader() leaves off (__BATCH_LEAN_SHADERS__ in
   * kernel/svm): a graph with anything else would render wrong without any other sign. */
  std::string found;
  const int *used = reinterpret_cast<const int *>(&scene_->dscene.data.svm_usage);
  for (int type = 0; type < NODE_NUM && found.empty(); type++) {
    if (used[type] && !batch_lean_svm_node(uint(type))) {
      found = "shader node type " + std::to_string(type) + " (kernel/svm/node_types_template.h)";
    }
  }
  static const char *const off_inputs[] = {"Sheen Weight",
                                           "Coat Weight",
                                           "Transmission Weight",
                                           "Subsurface Weight",
                                           "Anisotropic",
                                           "Thin Film Thickness",
                                           "Diffuse Roughness"};
  for (const Shader *shader : scene_->shaders) {
    if (!found.empty()) {
      break;
    }
    if (!shader->graph) {
      continue;
    }
    for (ShaderNode *node : shader->graph->nodes) {
      const ClosureType closure = node->get_closure_type();
      if (closure == CLOSURE_BSDF_PRINCIPLED_ID) {
        for (const char *name : off_inputs) {
          const ShaderInput *input = node->input(name);
          if (input && (input->link || node->get_float(input->socket_type) != 0.0f)) {
            found = "Principled BSDF input '" + std::string(name) + "' in shader '" +
                    shader->name.string() + "'";
          }
        }
      }
      else if (CLOSURE_IS_BSDF(closure)) {
        found = "BSDF node '" + node->type->name.string() + "' in shader '" +
                shader->name.string() + "'";
      }
    }
  }
  if (!found.empty()) {
    throw std::runtime_error("the scene has a " + found +
                             ", which the CUDA kernels were built without; rebuild with "
                             "LEAN_SHADERS=0 scripts/build.sh");
  }
#endif
}

int BatchCore::change_generation()
{
  if (!gen_open_) {
    gen_++;
    gen_open_ = true;
    /* Keep the list bounded. */
    const int oldest = gen_ - 4096;
    visibility_changes_.erase(
        std::remove_if(visibility_changes_.begin(),
                       visibility_changes_.end(),
                       [oldest](const std::pair<int, int> &o) { return o.first <= oldest; }),
        visibility_changes_.end());
  }
  return gen_;
}

void BatchCore::mark_scene_change()
{
  scene_change_gen_ = change_generation();
}

void BatchCore::set_pixel_state(uint64_t ctrl,
                                uint64_t flags,
                                int moved_since_gen,
                                int moving_since_gen,
                                float sharp_pdf,
                                uint32_t static_seed)
{
  const thread_scoped_lock lock(scene_->mutex);
  scene_->camera->set_batch_pixel_state(ctrl,
                                        flags,
                                        moved_since_gen,
                                        std::max(moved_since_gen, moving_since_gen),
                                        sharp_pdf,
                                        static_seed);
}

void BatchCore::set_bvh_refit_limit(int limit)
{
  const thread_scoped_lock lock(scene_->mutex);
  scene_->params.batch_bvh_refit_limit = std::max(0, limit);
}

void BatchCore::set_wavefront_scale(float scale)
{
  session_->device->batch_concurrent_states_factor = std::max(scale, 0.0f);
}

void BatchCore::set_dense_paths(bool on)
{
  session_->device->batch_dense_paths = on;
}

void BatchCore::set_ray_refill(bool on)
{
#ifdef CYCLES_BATCH_KERNEL_FEATURES
  /* The kernels have the refill loop only without curves, points, splats and object motion
   * (__BATCH_RAY_REFILL__ in kernel/bvh/bvh.h). */
  const uint64_t other_primitives = KERNEL_FEATURE_HAIR | KERNEL_FEATURE_POINTCLOUD |
                                    KERNEL_FEATURE_GSPLATS | KERNEL_FEATURE_OBJECT_MOTION;
  const bool value = on && is_gpu_ && !(uint64_t(CYCLES_BATCH_KERNEL_FEATURES) & other_primitives);
  if (session_->device->batch_ray_refill != value) {
    /* The scene BVH is built with what the refill kernels read. */
    session_->device->batch_ray_refill = value;
    rebuild_scene_bvh();
  }
#else
  (void)on;
  session_->device->batch_ray_refill = false;
#endif
}

bool BatchCore::ray_refill() const
{
  return session_->device->batch_ray_refill;
}

void BatchCore::rebuild_scene_bvh()
{
  /* What the build of the scene BVH makes has changed: no refit at the next update. */
  const thread_scoped_lock lock(scene_->mutex);
  scene_->geometry_manager->batch_tag_build();
  scene_->geometry_manager->tag_update(scene_, GeometryManager::TRANSFORM_MODIFIED);
}

void BatchCore::set_env_roots(bool on)
{
  /* Used by the refill kernels: set_ray_refill() decides whether they exist. */
  const bool value = on && is_gpu_;
  if (session_->device->batch_env_roots != value) {
    session_->device->batch_env_roots = value;
    rebuild_scene_bvh();
  }
}

bool BatchCore::env_roots() const
{
  return session_->device->batch_ray_refill && scene_->dscene.data.bvh.batch_num_env_roots != 0;
}

int BatchCore::env_groupings() const
{
  return scene_->geometry_manager->batch_env_groupings();
}

void BatchCore::set_wide_bvh(int rays)
{
  /* The wide kernels are refill kernels: set_ray_refill() decides whether they exist. */
  const int value = is_gpu_ ? (rays & 3) : 0;
  if (session_->device->batch_wide_bvh != value) {
    session_->device->batch_wide_bvh = value;
    rebuild_scene_bvh();
  }
}

int BatchCore::wide_bvh() const
{
  /* In use once the scene has the tree (GeometryManager::device_update_bvh()). */
  return (session_->device->batch_ray_refill && scene_->dscene.batch_wide_nodes.size() != 0) ?
             session_->device->batch_wide_bvh :
             0;
}

int BatchCore::wide_bvh_builds() const
{
  return scene_->geometry_manager->batch_wide_builds();
}

int BatchCore::wide_bvh_top_builds() const
{
  return scene_->geometry_manager->batch_wide_top_builds();
}

int BatchCore::wide_bvh_top_refits() const
{
  return scene_->geometry_manager->batch_wide_top_refits();
}

void BatchCore::set_shadow_alloc(bool on)
{
  session_->device->batch_shadow_alloc = on && is_gpu_;
}

void BatchCore::set_compact_states(bool on)
{
  session_->device->batch_compact_states = on && is_gpu_;
}

int BatchCore::shading_compactions() const
{
  return session_->device->batch_shading_compactions;
}

int BatchCore::ray_refill_checks() const
{
  return session_->device->batch_refill_checks;
}

int BatchCore::bvh_refits() const
{
  return scene_->geometry_manager->batch_bvh_refits();
}

int BatchCore::leaf_tris_builds() const
{
  return scene_->geometry_manager->batch_leaf_tris_builds();
}

void BatchCore::set_motion_epsilon(float eps)
{
  motion_eps_ = std::max(0.0f, eps);
}

void BatchCore::moved_objects(int since_gen, std::vector<int> &ids, std::vector<int> &envs) const
{
  ids.clear();
  envs.clear();
  for (size_t i = 0; i < objects_.size(); i++) {
    if (last_move_gen_[i] > since_gen) {
      ids.push_back((int)i);
      envs.push_back(objects_[i]->get_env_id());
    }
  }
}

std::vector<int> BatchCore::visibility_change_envs(int since_gen) const
{
  std::vector<int> envs;
  for (const std::pair<int, int> &o : visibility_changes_) {
    if (o.first > since_gen) {
      envs.push_back(o.second);
    }
  }
  std::sort(envs.begin(), envs.end());
  envs.erase(std::unique(envs.begin(), envs.end()), envs.end());
  return envs;
}

void BatchCore::read_pass(const std::string &name, uint64_t dst_ptr, int num_components)
{
  if (!session_started_) {
    throw std::runtime_error("read_pass() before render()");
  }
  const auto t0 = Clock::now();

  PathTrace *path_trace = session_->get_path_trace();
  if (!path_trace || path_trace->get_num_works() != 1) {
    throw std::runtime_error("expected exactly one path trace work (single device)");
  }
  PathTraceWork *work = path_trace->get_work(0);
  RenderBuffers *buffers = work->get_render_buffers();

  const BufferPass *pass = buffers->params.find_pass(name);
  if (!pass) {
    throw std::invalid_argument("pass '" + name + "' was not rendered; add it with set_passes");
  }
  const PassAccessor::PassAccessInfo info(*pass);
  const float exposure = scene_->film->get_exposure();

  if (is_gpu_) {
    PassAccessor::Destination dst(nullptr, num_components);
    dst.d_pixels = (device_ptr)dst_ptr;
    const PassAccessorGPU accessor(queue_.get(), info, exposure, samples_);
    if (!work->get_render_tile_pixels(accessor, dst)) {
      throw std::runtime_error("failed to read pass '" + name + "'");
    }
  }
  else {
    PassAccessor::Destination dst((float *)dst_ptr, num_components);
    const PassAccessorCPU accessor(info, exposure, samples_);
    if (!work->get_render_tile_pixels(accessor, dst)) {
      throw std::runtime_error("failed to read pass '" + name + "'");
    }
  }
  timing_.readback_ms = ms_since(t0);
}

void BatchCore::denoise(uint64_t color,
                        int color_stride,
                        uint64_t albedo,
                        uint64_t normal,
                        uint64_t output,
                        int width,
                        int height,
                        const std::string &quality)
{
  const auto t0 = Clock::now();
  if (!oidn_device_) {
    OIDNDevice dev;
    if (is_gpu_) {
      /* Default stream: OIDN synchronizes with it, and torch callers synchronize before reading. */
      const int ids[1] = {cuda_ordinal_};
      const cudaStream_t streams[1] = {nullptr};
      dev = oidnNewCUDADevice(ids, streams, 1);
    }
    else {
      dev = oidnNewDevice(OIDN_DEVICE_TYPE_CPU);
    }
    if (!dev) {
      throw std::runtime_error("failed to create OIDN device");
    }
    oidnCommitDevice(dev);
    const char *msg = nullptr;
    if (oidnGetDeviceError(dev, &msg) != OIDN_ERROR_NONE) {
      const std::string err = msg ? msg : "unknown";
      oidnReleaseDevice(dev);
      throw std::runtime_error("OIDN device error: " + err);
    }
    oidn_device_ = dev;
    oidn_filter_ = oidnNewFilter(dev, "RT");
  }
  OIDNDevice dev = (OIDNDevice)oidn_device_;
  OIDNFilter filter = (OIDNFilter)oidn_filter_;

  const size_t f = sizeof(float);
  oidnSetSharedFilterImage(filter, "color", (void *)color, OIDN_FORMAT_FLOAT3, width, height, 0,
                           f * color_stride, f * color_stride * width);
  if (albedo) {
    oidnSetSharedFilterImage(
        filter, "albedo", (void *)albedo, OIDN_FORMAT_FLOAT3, width, height, 0, 3 * f, 3 * f * width);
  }
  else {
    oidnUnsetFilterImage(filter, "albedo");
  }
  if (normal && albedo) {
    oidnSetSharedFilterImage(
        filter, "normal", (void *)normal, OIDN_FORMAT_FLOAT3, width, height, 0, 3 * f, 3 * f * width);
  }
  else {
    oidnUnsetFilterImage(filter, "normal");
  }
  oidnSetSharedFilterImage(
      filter, "output", (void *)output, OIDN_FORMAT_FLOAT3, width, height, 0, 3 * f, 3 * f * width);
  oidnSetFilterBool(filter, "hdr", true);
  int q = OIDN_QUALITY_DEFAULT;
  if (quality == "fast") {
    q = OIDN_QUALITY_FAST;
  }
  else if (quality == "balanced") {
    q = OIDN_QUALITY_BALANCED;
  }
  else if (quality == "high") {
    q = OIDN_QUALITY_HIGH;
  }
  oidnSetFilterInt(filter, "quality", q);
  oidnCommitFilter(filter);
  oidnExecuteFilter(filter);
  oidnSyncDevice(dev);

  const char *msg = nullptr;
  if (oidnGetDeviceError(dev, &msg) != OIDN_ERROR_NONE) {
    throw std::runtime_error(std::string("OIDN error: ") + (msg ? msg : "unknown"));
  }
  timing_.denoise_ms = ms_since(t0);
}

}  // namespace cycles_batch

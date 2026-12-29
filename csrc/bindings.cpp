#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "batch_core.h"

namespace nb = nanobind;
using namespace nb::literals;
using cycles_batch::BatchCore;
using cycles_batch::MaterialDesc;

template<typename T> using CArr = nb::ndarray<const T, nb::c_contig, nb::device::cpu>;

namespace {

template<typename T> void check_shape(const CArr<T> &a, std::initializer_list<int64_t> tail, const char *name)
{
  const size_t nd = tail.size() + 1;
  if (a.ndim() != nd) {
    throw nb::value_error((std::string(name) + ": wrong number of dimensions").c_str());
  }
  size_t i = 1;
  for (int64_t d : tail) {
    if ((int64_t)a.shape(i) != d) {
      throw nb::value_error((std::string(name) + ": wrong shape").c_str());
    }
    i++;
  }
}

}  // namespace

NB_MODULE(_core, m)
{
  m.def("init_paths", &cycles_batch::init_paths, "install_dir"_a,
        "Point Cycles at its kernels/data directory. Call once before creating a BatchCore.");

  m.doc() = "cycles_batch native core: resident Cycles scene with tiled multi-camera rendering";

  nb::class_<MaterialDesc>(m, "MaterialDesc")
      .def(nb::init<>())
      .def_prop_rw(
          "base_color",
          [](const MaterialDesc &d) { return std::vector<float>(d.base_color, d.base_color + 3); },
          [](MaterialDesc &d, const std::vector<float> &v) {
            for (int i = 0; i < 3; i++) d.base_color[i] = v.at(i);
          })
      .def_prop_rw(
          "emission_color",
          [](const MaterialDesc &d) {
            return std::vector<float>(d.emission_color, d.emission_color + 3);
          },
          [](MaterialDesc &d, const std::vector<float> &v) {
            for (int i = 0; i < 3; i++) d.emission_color[i] = v.at(i);
          })
      .def_prop_rw(
          "uv_scale",
          [](const MaterialDesc &d) { return std::vector<float>(d.uv_scale, d.uv_scale + 2); },
          [](MaterialDesc &d, const std::vector<float> &v) {
            for (int i = 0; i < 2; i++) d.uv_scale[i] = v.at(i);
          })
      .def_prop_rw(
          "uv_offset",
          [](const MaterialDesc &d) { return std::vector<float>(d.uv_offset, d.uv_offset + 2); },
          [](MaterialDesc &d, const std::vector<float> &v) {
            for (int i = 0; i < 2; i++) d.uv_offset[i] = v.at(i);
          })
      .def_rw("roughness", &MaterialDesc::roughness)
      .def_rw("metallic", &MaterialDesc::metallic)
      .def_rw("opacity", &MaterialDesc::opacity)
      .def_rw("emission_strength", &MaterialDesc::emission_strength)
      .def_rw("ior", &MaterialDesc::ior)
      .def_rw("base_color_texture", &MaterialDesc::base_color_texture)
      .def_rw("roughness_texture", &MaterialDesc::roughness_texture)
      .def_rw("metallic_texture", &MaterialDesc::metallic_texture)
      .def_rw("normal_texture", &MaterialDesc::normal_texture)
      .def_rw("opacity_texture", &MaterialDesc::opacity_texture)
      .def_rw("roughness_channel", &MaterialDesc::roughness_channel)
      .def_rw("normal_flip_u", &MaterialDesc::normal_flip_u)
      .def_rw("normal_flip_v", &MaterialDesc::normal_flip_v)
      .def_rw("roughness_texture_influence", &MaterialDesc::roughness_texture_influence)
      .def_rw("metallic_texture_influence", &MaterialDesc::metallic_texture_influence)
      .def_rw("metallic_channel", &MaterialDesc::metallic_channel)
      .def_rw("normal_strength", &MaterialDesc::normal_strength);

  nb::class_<BatchCore>(m, "BatchCore")
      .def(nb::init<const std::string &, int, int, bool, bool>(), "device"_a = "cuda",
           "cuda_ordinal"_a = 0, "threads"_a = 0, "single_pass"_a = true, "tuned_bvh"_a = true)
      .def("set_film", &BatchCore::set_film, "width"_a, "height"_a)
      .def("set_samples", &BatchCore::set_samples, "spp"_a)
      .def("set_seed", &BatchCore::set_seed, "seed"_a)
      .def("set_max_bounces", &BatchCore::set_max_bounces, "total"_a, "diffuse"_a, "glossy"_a,
           "transmission"_a, "transparent"_a)
      .def("set_pixel_filter", &BatchCore::set_pixel_filter, "width_px"_a)
      .def("set_passes", &BatchCore::set_passes, "passes"_a)
      .def("add_material", &BatchCore::add_material, "desc"_a)
      .def(
          "add_mesh",
          [](BatchCore &self, CArr<float> positions, CArr<int32_t> triangles,
             std::optional<CArr<float>> normals, std::optional<CArr<float>> corner_uvs,
             std::optional<CArr<int32_t>> tri_material_slot, const std::vector<int> &material_ids,
             bool smooth) {
            check_shape(positions, {3}, "positions");
            check_shape(triangles, {3}, "triangles");
            const int64_t nv = positions.shape(0), nt = triangles.shape(0);
            if (normals) {
              check_shape(*normals, {3}, "normals");
              if ((int64_t)normals->shape(0) != nv) throw nb::value_error("normals: need (V,3)");
            }
            if (corner_uvs) {
              check_shape(*corner_uvs, {2}, "corner_uvs");
              if ((int64_t)corner_uvs->shape(0) != nt * 3)
                throw nb::value_error("corner_uvs: need (T*3,2)");
            }
            if (tri_material_slot && (int64_t)tri_material_slot->size() != nt) {
              throw nb::value_error("tri_material_slot: need (T,)");
            }
            nb::gil_scoped_release release;
            return self.add_mesh(positions.data(), nv, triangles.data(), nt,
                                 normals ? normals->data() : nullptr,
                                 corner_uvs ? corner_uvs->data() : nullptr,
                                 tri_material_slot ? tri_material_slot->data() : nullptr,
                                 material_ids, smooth);
          },
          "positions"_a, "triangles"_a, "normals"_a = nb::none(), "corner_uvs"_a = nb::none(),
          "tri_material_slot"_a = nb::none(), "material_ids"_a = std::vector<int>(),
          "smooth"_a = true)
      .def(
          "add_object",
          [](BatchCore &self, int mesh_id, CArr<float> transform, int pass_id, uint32_t vis,
             int env_id) {
            if (transform.size() != 12) throw nb::value_error("transform must be 3x4");
            return self.add_object(mesh_id, transform.data(), pass_id, vis, env_id);
          },
          "mesh_id"_a, "transform"_a, "pass_id"_a = 0, "visibility"_a = 0, "env_id"_a = -1)
      .def("set_object_visibility", &BatchCore::set_object_visibility, "object_id"_a,
           "visible"_a)
      .def("set_object_env", &BatchCore::set_object_env, "object_id"_a, "env_id"_a)
      .def(
          "set_object_transforms",
          [](BatchCore &self, CArr<int32_t> ids, CArr<float> transforms) {
            check_shape(transforms, {3, 4}, "transforms");
            if (ids.size() != transforms.shape(0)) throw nb::value_error("ids/transforms length");
            nb::gil_scoped_release release;
            self.set_object_transforms(ids.data(), transforms.data(), (int64_t)ids.size());
          },
          "object_ids"_a, "transforms"_a)
      .def(
          "add_light",
          [](BatchCore &self, const std::string &type, CArr<float> transform,
             std::vector<float> color, float strength, float size_u, float size_v,
             float spot_angle, bool cast_shadow, int env_id) {
            if (transform.size() != 12) throw nb::value_error("transform must be 3x4");
            if (color.size() != 3) throw nb::value_error("color must have 3 values");
            return self.add_light(type, transform.data(), color.data(), strength, size_u, size_v,
                                  spot_angle, cast_shadow, env_id);
          },
          "type"_a, "transform"_a, "color"_a, "strength"_a, "size_u"_a = 0.0f,
          "size_v"_a = 0.0f, "spot_angle"_a = 0.785398f, "cast_shadow"_a = true,
          "env_id"_a = -1)
      .def(
          "set_background",
          [](BatchCore &self, std::vector<float> color, float strength, const std::string &hdri,
             std::vector<float> ambient) {
            if (color.size() != 3 || ambient.size() != 3) {
              throw nb::value_error("color and ambient must have 3 values");
            }
            self.set_background(color.data(), strength, hdri, ambient.data());
          },
          "color"_a, "strength"_a = 1.0f, "hdri_path"_a = "",
          "ambient"_a = std::vector<float>{0.0f, 0.0f, 0.0f})
      .def(
          "set_tiled_cameras",
          [](BatchCore &self, int tw, int th, int tiles_x, CArr<float> c2w,
             CArr<float> rastertocamera, CArr<float> near_far,
             std::optional<CArr<int32_t>> env_ids) {
            check_shape(c2w, {3, 4}, "c2w");
            check_shape(rastertocamera, {4, 4}, "rastertocamera");
            check_shape(near_far, {2}, "near_far");
            const int64_t n = c2w.shape(0);
            if ((int64_t)rastertocamera.shape(0) != n || (int64_t)near_far.shape(0) != n)
              throw nb::value_error("c2w/rastertocamera/near_far length mismatch");
            if (env_ids && (int64_t)env_ids->size() != n)
              throw nb::value_error("env_ids length must match the number of cameras");
            self.set_tiled_cameras(tw, th, tiles_x, c2w.data(), rastertocamera.data(),
                                   near_far.data(), n, env_ids ? env_ids->data() : nullptr);
          },
          "tile_width"_a, "tile_height"_a, "tiles_x"_a, "c2w"_a, "rastertocamera"_a,
          "near_far"_a, "env_ids"_a = nb::none())
      .def(
          "set_single_camera",
          [](BatchCore &self, CArr<float> c2w, float fov_y, float near_clip, float far_clip) {
            if (c2w.size() != 12) throw nb::value_error("c2w must be 3x4");
            self.set_single_camera(c2w.data(), fov_y, near_clip, far_clip);
          },
          "c2w"_a, "fov_y"_a, "near"_a, "far"_a)
      .def(
          "render",
          [](BatchCore &self) {
            nb::gil_scoped_release release;
            self.render();
          })
      .def(
          "read_pass",
          [](BatchCore &self, const std::string &name, uint64_t ptr, int nc) {
            nb::gil_scoped_release release;
            self.read_pass(name, ptr, nc);
          },
          "name"_a, "dst_ptr"_a, "num_components"_a)
      .def(
          "denoise",
          [](BatchCore &self, uint64_t color, int color_stride, uint64_t albedo, uint64_t normal,
             uint64_t output, int width, int height, const std::string &quality) {
            nb::gil_scoped_release release;
            self.denoise(color, color_stride, albedo, normal, output, width, height, quality);
          },
          "color"_a, "color_stride"_a, "albedo"_a, "normal"_a, "output"_a, "width"_a, "height"_a,
          "quality"_a = "balanced")
      .def("set_pixel_state", &BatchCore::set_pixel_state, "ctrl"_a, "flags"_a,
           "moved_since_gen"_a, "moving_since_gen"_a = -1, "sharp_pdf"_a = 10.0f,
           "static_seed"_a = 0u,
           "Per-pixel sample control ((start << 16) | [0x8000: static_seed] | count: the first "
           "count scheduled samples, as samples start.. of the pixel's sequence) and touch flags "
           "(uint32 arrays, device addresses, 0 = off) for the next render.")
      .def("set_motion_epsilon", &BatchCore::set_motion_epsilon, "eps"_a)
      .def("set_bvh_refit_limit", &BatchCore::set_bvh_refit_limit, "limit"_a,
           "Refit the scene BVH's top level in place for this many transform-only updates in a "
           "row before building it again (0: build on every update).")
      .def("set_wavefront_scale", &BatchCore::set_wavefront_scale, "scale"_a,
           "Scale the GPU wavefront (concurrent path states); call before the first render.")
      .def("set_dense_paths", &BatchCore::set_dense_paths, "on"_a,
           "Give path states only to the samples that pixels take (see set_pixel_state).")
      .def("set_ray_refill", &BatchCore::set_ray_refill, "on"_a,
           "Persistent intersection kernels whose threads take a new ray when theirs is done.")
      .def_prop_ro("ray_refill", &BatchCore::ray_refill,
                   "Whether ray refill is in use (set_ray_refill, and kernels built with it).")
      .def("set_env_roots", &BatchCore::set_env_roots, "on"_a,
           "A subtree per env in the scene BVH's top level, where the refill kernels start.")
      .def_prop_ro("env_roots", &BatchCore::env_roots,
                   "Whether the scene BVH's top level has a subtree per env.")
      .def_prop_ro("env_groupings", &BatchCore::env_groupings,
                   "Times the top level was regrouped by env (every full build).")
      .def("set_wide_bvh", &BatchCore::set_wide_bvh, "rays"_a,
           "The ray refill kernels trace in a compressed 8-wide BVH built next to the BVH2: "
           "1 the shadow rays, 2 the closest-hit rays, 3 both, 0 off.")
      .def_prop_ro("wide_bvh", &BatchCore::wide_bvh,
                   "The rays traced in the 8-wide tree (as set_wide_bvh), 0 while the scene "
                   "has no such tree.")
      .def_prop_ro("wide_bvh_builds", &BatchCore::wide_bvh_builds,
                   "Times the mesh trees of the 8-wide tree were made and uploaded.")
      .def_prop_ro("wide_bvh_top_builds", &BatchCore::wide_bvh_top_builds,
                   "Times the top levels of the 8-wide tree were built.")
      .def_prop_ro("wide_bvh_top_refits", &BatchCore::wide_bvh_top_refits,
                   "Times the top levels of the 8-wide tree were refitted.")
      .def_prop_ro("ray_refill_checks", &BatchCore::ray_refill_checks,
                   "Kernel launches checked with CYCLES_BATCH_REFILL_CHECK set.")
      .def("set_shadow_alloc", &BatchCore::set_shadow_alloc, "on"_a,
           "The lanes of a warp take their shadow path states with one counter update (CUDA).")
      .def("set_compact_states", &BatchCore::set_compact_states, "on"_a,
           "Compact the path states before the shading kernel runs on a sparse set of paths.")
      .def_prop_ro("shading_compactions", &BatchCore::shading_compactions,
                   "Times the path states were compacted before a shading launch.")
      .def("set_light_tree_auto", &BatchCore::set_light_tree_auto, "on"_a,
           "No light tree while the scene has one light and no emissive material.")
      .def_prop_ro("light_tree", &BatchCore::light_tree,
                   "Whether the last render sampled lights with the light tree.")
      .def_prop_ro_static(
          "lean_shaders", [](nb::handle) { return BatchCore::lean_shaders(); },
          "Whether the CUDA kernels have only the shader nodes and Principled BSDF layers "
          "that cycles_batch's materials use (scripts/build.sh, LEAN_SHADERS).")
      .def_prop_ro("bvh_refits", &BatchCore::bvh_refits)
      .def_prop_ro("leaf_tris_builds", &BatchCore::leaf_tris_builds,
                   "Times the triangles in leaf order (ray refill) were made and uploaded.")
      .def_prop_ro("generation", &BatchCore::generation)
      .def_prop_ro("scene_change_generation", &BatchCore::scene_change_generation)
      .def(
          "moved_objects",
          [](const BatchCore &self, int since_gen) {
            std::vector<int> ids, envs;
            self.moved_objects(since_gen, ids, envs);
            return std::make_pair(ids, envs);
          },
          "since_gen"_a,
          "(object ids, env ids) of objects whose last counted move is after generation since_gen.")
      .def("visibility_change_envs", &BatchCore::visibility_change_envs, "since_gen"_a)
      .def_prop_ro("width", &BatchCore::width)
      .def_prop_ro("height", &BatchCore::height)
      .def_prop_ro("is_gpu", &BatchCore::is_gpu)
      .def_prop_ro("device_description", &BatchCore::device_description)
      .def("last_timing", [](const BatchCore &self) {
        const auto t = self.last_timing();
        nb::dict d;
        d["render_ms"] = t.render_ms;
        d["readback_ms"] = t.readback_ms;
        d["denoise_ms"] = t.denoise_ms;
        return d;
      });
}

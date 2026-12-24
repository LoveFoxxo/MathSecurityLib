file(MAKE_DIRECTORY "${COOT_VK_SHADER_OUT_DIR}")

set(COOT_VK_SHADERS
  accu_f32.comp
  accu_f32_f64.comp
  accu_f64.comp
  accu_subview_f32.comp
  accu_subview_f32_f64.comp
  accu_subview_f64.comp
  dot_f32.comp
  dot_f32_f64.comp
  dot_f64.comp
  fill_f32.comp
  fill_f64.comp
  rel_eq_scalar_f32.comp
  rel_eq_scalar_f64.comp
  rel_all_neq_rowwise_u64.comp
  rel_all_neq_rowwise_f64.comp
  rel_all_neq_rowwise_f32.comp
  rel_all_neq_colwise_u64.comp
  rel_all_neq_colwise_f64.comp
  rel_all_neq_colwise_f32.comp
  rel_all_neq_vec_u64.comp
  rel_all_neq_vec_f64.comp
  rel_all_neq_vec_f32.comp
)

foreach(shader_file IN LISTS COOT_VK_SHADERS)
  set(src "${COOT_VK_SHADER_SRC_DIR}/${shader_file}")
  set(dst "${COOT_VK_SHADER_OUT_DIR}/${shader_file}.spv")
  execute_process(
    COMMAND "${COOT_VK_GLSLC}" -fshader-stage=compute -O "${src}" -o "${dst}"
    RESULT_VARIABLE shader_result
    OUTPUT_VARIABLE shader_stdout
    ERROR_VARIABLE shader_stderr
  )
endforeach()

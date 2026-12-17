# Pinned third-party C++ sources. The dev container pre-fetches the same tags into $FORGE_DEPS_DIR
# (docker/Dockerfile.dev checks the commit hashes); CI runners fetch them here at configure time.
#   GoogleTest v1.18.0  063de7e9578f82b369302001269680b4b1553359  (BSD-3-Clause)
#   CUTLASS    v4.8.1   2c85f497547eb441f0fe80bfb0fb2e6f9add1719  (BSD-3-Clause)
#   xgrammar   v0.2.9   8f9a1279fdbed47739bd75b4099d1d059a1ce3e0  (Apache-2.0)
#   nanobind   3.1.0    from the Python package of the same version (BSD-3-Clause)
include(FetchContent)

function(forge_fetch_googletest)
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG 063de7e9578f82b369302001269680b4b1553359  # v1.18.0
    EXCLUDE_FROM_ALL)
  FetchContent_MakeAvailable(googletest)
endfunction()

# xgrammar: fetched without being added, so the caller adds it with its own options.
function(forge_fetch_xgrammar)
  FetchContent_Declare(xgrammar
    GIT_REPOSITORY https://github.com/mlc-ai/xgrammar.git
    GIT_TAG 8f9a1279fdbed47739bd75b4099d1d059a1ce3e0  # v0.2.9
    GIT_SUBMODULES_RECURSE ON
    SOURCE_SUBDIR _not_added_here)
  FetchContent_MakeAvailable(xgrammar)
  set(XGRAMMAR_SOURCE "${xgrammar_SOURCE_DIR}" PARENT_SCOPE)
endfunction()

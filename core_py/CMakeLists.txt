# forge_core_py: nanobind bindings for forge_core, installed as the Python module forge._core.
find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND ${Python_EXECUTABLE} -m nanobind --cmake_dir
                OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(forge_core_py NB_STATIC module.cpp)
set_target_properties(forge_core_py PROPERTIES OUTPUT_NAME _core)
target_link_libraries(forge_core_py PRIVATE forge_core)  # no -W flags: nanobind headers are not ours

# forge_grammar: constrained decoding on xgrammar's C++ core. Only the Python module uses it, so
# the host-only sanitizer and GoogleTest builds don't compile xgrammar.
option(FORGE_GRAMMAR "Build the grammar engine on xgrammar's C++ core" ON)
if(FORGE_GRAMMAR)
  if(FORGE_DEPS_DIR AND EXISTS "${FORGE_DEPS_DIR}/xgrammar/CMakeLists.txt")
    set(XGRAMMAR_SOURCE "${FORGE_DEPS_DIR}/xgrammar")
  else()  # CI runners: same pinned commit, fetched at configure time
    include(${PROJECT_SOURCE_DIR}/cmake/deps.cmake)
    forge_fetch_xgrammar()
  endif()
  set(XGRAMMAR_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)
  set(XGRAMMAR_ENABLE_CPPTRACE OFF CACHE BOOL "" FORCE)
  add_subdirectory(${XGRAMMAR_SOURCE} ${CMAKE_BINARY_DIR}/xgrammar EXCLUDE_FROM_ALL)
  set_target_properties(xgrammar PROPERTIES SYSTEM ON)  # its headers are not ours: no warnings from them
  add_library(forge_grammar STATIC ${PROJECT_SOURCE_DIR}/core/src/grammar.cpp)
  target_include_directories(forge_grammar PUBLIC ${PROJECT_SOURCE_DIR}/core/include)
  target_link_libraries(forge_grammar PRIVATE xgrammar forge_warnings)
  target_compile_definitions(forge_grammar PUBLIC FORGE_WITH_GRAMMAR=1)
  target_link_libraries(forge_core_py PRIVATE forge_grammar)
endif()

install(TARGETS forge_core_py LIBRARY DESTINATION forge)

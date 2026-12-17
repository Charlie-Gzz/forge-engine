// nanobind proof: a module with one function, imported from Python by run_proofs.py.
#include <nanobind/nanobind.h>

NB_MODULE(nb_proof, m) {
  m.def("add", [](int a, int b) { return a + b; });
}

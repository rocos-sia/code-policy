#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pin_ik/pin_ik.hpp>

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

PIN_IK::SolveType parse_solve_type(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (s == "speed") return PIN_IK::Speed;
  if (s == "distance") return PIN_IK::Distance;
  if (s == "manip1") return PIN_IK::Manip1;
  if (s == "manip2") return PIN_IK::Manip2;
  if (s == "manip3") return PIN_IK::Manip3;
  throw std::invalid_argument("Unknown solve_type: " + s);
}

pinocchio::SE3 mat4_to_se3(const Eigen::Matrix4d& T) {
  return pinocchio::SE3(T.block<3, 3>(0, 0), T.block<3, 1>(0, 3));
}

class PyPinIK {
public:
  PyPinIK(const std::string& base_link,
          const std::string& tip_link,
          const std::string& urdf_xml,
          double timeout,
          double eps,
          const std::string& solve_type)
      : solver_(base_link, tip_link, urdf_xml, timeout, eps, parse_solve_type(solve_type)),
        tip_link_(tip_link) {
    if (!solver_.getModel(model_)) {
      throw std::runtime_error("PIN_IK failed to initialize from URDF");
    }
    data_ = std::make_unique<pinocchio::Data>(model_);
    tip_frame_id_ = model_.getFrameId(tip_link_);
    if (tip_frame_id_ >= static_cast<pinocchio::FrameIndex>(model_.nframes)) {
      throw std::runtime_error("Tip frame not found in extracted Pinocchio model: " + tip_link_);
    }
  }

  int nv() const { return model_.nv; }
  int nq() const { return model_.nq; }

  py::tuple get_limits() {
    Eigen::VectorXd lb, ub;
    solver_.getLimits(lb, ub);
    return py::make_tuple(lb, ub);
  }

  bool set_limits(Eigen::VectorXd lb, Eigen::VectorXd ub) {
    return solver_.setLimits(lb, ub);
  }

  void set_solve_type(const std::string& solve_type) {
    solver_.SetSolveType(parse_solve_type(solve_type));
  }

  void set_random_seed(std::uint64_t seed) {
    solver_.setRandomSeed(seed);
  }

  Eigen::Matrix4d fk(const Eigen::VectorXd& angles) {
    if (angles.size() != model_.nv) {
      throw std::invalid_argument("Expected angle vector of size " + std::to_string(model_.nv));
    }
    Eigen::VectorXd q = PIN_IK::toPinocchioConfiguration(model_, angles);
    pinocchio::forwardKinematics(model_, *data_, q);
    pinocchio::updateFramePlacement(model_, *data_, tip_frame_id_);
    return data_->oMf[tip_frame_id_].toHomogeneousMatrix();
  }

  py::tuple solve(const Eigen::Matrix4d& T_target,
                  const Eigen::VectorXd& q_seed,
                  const Eigen::Matrix<double, 6, 1>& bounds) {
    if (q_seed.size() != model_.nv) {
      throw std::invalid_argument("Expected q_seed of size " + std::to_string(model_.nv));
    }
    pinocchio::SE3 target = mat4_to_se3(T_target);
    pinocchio::Motion b(bounds.head<3>(), bounds.tail<3>());
    Eigen::VectorXd q_out;
    int n_sols = -1;
    {
      py::gil_scoped_release release;
      n_sols = solver_.CartToJnt(q_seed, target, q_out, b);
    }
    return py::make_tuple(n_sols > 0, q_out, n_sols);
  }

  py::tuple solve_all(const Eigen::Matrix4d& T_target,
                      const Eigen::VectorXd& q_seed,
                      const Eigen::Matrix<double, 6, 1>& bounds) {
    if (q_seed.size() != model_.nv) {
      throw std::invalid_argument("Expected q_seed of size " + std::to_string(model_.nv));
    }
    pinocchio::SE3 target = mat4_to_se3(T_target);
    pinocchio::Motion b(bounds.head<3>(), bounds.tail<3>());
    Eigen::VectorXd q_out;
    std::vector<Eigen::VectorXd> sols;
    std::vector<std::pair<double, unsigned int>> errs;
    int n_sols = -1;
    {
      py::gil_scoped_release release;
      n_sols = solver_.CartToJnt(q_seed, target, q_out, b);
      if (n_sols > 0) {
        solver_.getSolutions(sols, errs);
      }
    }
    std::vector<double> err_vals;
    err_vals.reserve(errs.size());
    for (const auto& e : errs) {
      err_vals.push_back(e.first);
    }
    return py::make_tuple(n_sols > 0, sols, err_vals);
  }

private:
  PIN_IK::PIN_IK solver_;
  std::string tip_link_;
  pinocchio::Model model_;
  std::unique_ptr<pinocchio::Data> data_;
  pinocchio::FrameIndex tip_frame_id_ = 0;
};

}  // namespace

PYBIND11_MODULE(pin_ik_py, m) {
  m.doc() = "Python bindings for PIN-IK (Pinocchio + NLopt real-time inverse kinematics)";

  py::class_<PyPinIK>(m, "PinIK")
      .def(py::init<const std::string&, const std::string&, const std::string&, double, double, const std::string&>(),
           py::arg("base_link"),
           py::arg("tip_link"),
           py::arg("urdf_xml"),
           py::arg("timeout") = 0.005,
           py::arg("eps") = 1e-5,
           py::arg("solve_type") = "speed")
      .def_property_readonly("nv", &PyPinIK::nv)
      .def_property_readonly("nq", &PyPinIK::nq)
      .def("get_limits", &PyPinIK::get_limits)
      .def("set_limits", &PyPinIK::set_limits, py::arg("lb"), py::arg("ub"))
      .def("set_solve_type", &PyPinIK::set_solve_type, py::arg("solve_type"))
      .def("set_random_seed", &PyPinIK::set_random_seed, py::arg("seed"))
      .def("fk", &PyPinIK::fk, py::arg("angles"))
      .def("solve", &PyPinIK::solve,
           py::arg("T_target"),
           py::arg("q_seed"),
           py::arg("bounds") = Eigen::Matrix<double, 6, 1>::Zero())
      .def("solve_all", &PyPinIK::solve_all,
           py::arg("T_target"),
           py::arg("q_seed"),
           py::arg("bounds") = Eigen::Matrix<double, 6, 1>::Zero());
}

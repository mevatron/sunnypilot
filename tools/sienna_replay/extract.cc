#include "schema/log.capnp.h"
#include <capnp/serialize.h>
#include <cmath>
#include <cstdio>
#include <kj/io.h>
#include <map>
#include <string>
#include <vector>
using E = cereal::Event;
int main() {
  std::map<std::string, FILE *> files;
  auto add = [&](const char *n, std::vector<double> a) {
    auto &f = files[n];
    if (!f)
      f = fopen((std::string(n) + ".bin").c_str(), "wb");
    if (!f || fwrite(a.data(), 8, a.size(), f) != a.size())
      exit(2);
  };
  kj::FdInputStream fd(0);
  kj::BufferedInputStreamWrapper in(fd);
  while (in.tryGetReadBuffer().size()) {
    capnp::InputStreamMessageReader msg(in);
    auto e = msg.getRoot<E>();
    double t = e.getLogMonoTime(), v = e.getValid();
    switch (e.which()) {
    case E::CAR_PARAMS: {
      auto p = e.getCarParams();
      if (std::string(p.getCarFingerprint().cStr()) != "TOYOTA_SIENNA") {
        fprintf(stderr, "Expected an original TOYOTA_SIENNA route\n");
        return 4;
      }
      auto s = p.getLateralTuning().getTorque();
      add("cp",
          {t, p.getWheelbase(), p.getCenterToFront(), p.getRotationalInertiaPerMass(), p.getTireStiffnessFrontPerMass(),
           p.getTireStiffnessRearPerMass(), p.getSteerRatio(), p.getSteerLimitTimer(), p.getSteerActuatorDelay(),
           s.getLatAccelFactor(), s.getLatAccelOffset(), s.getFriction(), s.getSteeringAngleDeadzoneDeg()});
      break;
    }
    case E::CAR_PARAMS_S_P: {
      auto a = e.getCarParamsSP().getNeuralNetworkLateralControl();
      fprintf(stderr, "NN model: %s %s fuzzy=%d\n", a.getModel().getName().cStr(), a.getModel().getPath().cStr(),
              a.getFuzzyFingerprint());
      break;
    }
    case E::CAR_STATE: {
      auto c = e.getCarState();
      add("car", {t, v, c.getVEgo(), c.getAEgo(), c.getSteeringAngleDeg(), c.getSteeringRateDeg(),
                  c.getSteeringTorqueEps(), c.getSteeringTorque(), double(c.getSteeringPressed())});
      break;
    }
    case E::CAR_CONTROL: {
      auto c = e.getCarControl();
      auto p = c.getOrientationNED();
      add("act", {t, c.getCurrentCurvature(), p.size() == 3 ? p[1] : NAN, c.getActuators().getTorque(),
                  double(c.getLatActive())});
      break;
    }
    case E::VEHICLE_PARAMETERS: {
      auto c = e.getVehicleParameters();
      add("vp", {t, c.getAngleOffsetDeg(), c.getRoll(), c.getStiffnessFactor(), c.getSteerRatio()});
      break;
    }
    case E::LATERAL_TORQUE_PARAMETERS: {
      auto c = e.getLateralTorqueParameters();
      add("tp", {t, v, double(c.getUseParams()), c.getLatAccelFactorFiltered(), c.getLatAccelOffsetFiltered(),
                 c.getFrictionCoefficientFiltered()});
      break;
    }
    case E::CONTROLS_STATE: {
      auto c = e.getControlsState();
      auto l = c.getLateralControlState();
      if (!l.isTorqueState())
        break;
      auto s = l.getTorqueState();
      add("cl", {t, v, double(s.getActive()), double(c.getLateralPlanMonoTime()), c.getCurvature(),
                 c.getDesiredCurvature(), s.getDesiredLateralAccel(), s.getActualLateralAccel(),
                 s.getDesiredLateralJerk(), s.getOutput(), s.getP(), s.getI(), s.getF()});
      break;
    }
    case E::MODEL_V2: {
      auto m = e.getModelV2();
      auto x = m.getOrientation().getX(), y = m.getOrientation().getY(), a = m.getAcceleration().getY();
      if (x.size() != 33 || y.size() != 33 || a.size() != 33)
        break;
      std::vector<double> row = {t, v};
      for (auto z : {x, y, a})
        for (float f : z)
          row.push_back(f);
      add("pred", row);
      break;
    }
    case E::SELFDRIVE_STATE:
      add("poll", {t});
      break;
    default:
      break;
    }
  }
  for (auto a : files)
    if (fclose(a.second))
      return 3;
}

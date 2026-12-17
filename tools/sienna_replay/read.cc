#include "schema/log.capnp.h"
#include <capnp/serialize.h>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <kj/io.h>
#include <map>
#include <string>
using E = cereal::Event;
template <class T> double y(T line, double d) {
  auto x = line.getX(), l = line.getY();
  if (x.size() != l.size())
    return NAN;
  for (unsigned i = 1; i < x.size(); i++)
    if (x[i - 1] <= d && d <= x[i] && x[i] > x[i - 1])
      return l[i - 1] + (l[i] - l[i - 1]) * (d - x[i - 1]) / (x[i] - x[i - 1]);
  return NAN;
}
int main() {
  std::map<std::string, FILE *> out;
  auto add = [&](const char *n, std::initializer_list<double> a) {
    auto &f = out[n];
    if (!f)
      f = fopen((std::string(n) + ".bin").c_str(), "wb");
    if (!f || fwrite(a.begin(), 8, a.size(), f) != a.size())
      exit(1);
  };
  kj::FdInputStream fd(0);
  kj::BufferedInputStreamWrapper in(fd);
  while (in.tryGetReadBuffer().size()) {
    capnp::InputStreamMessageReader msg(in);
    auto e = msg.getRoot<E>();
    double t = e.getLogMonoTime(), v = e.getValid();
    switch (e.which()) {
    case E::CAR_PARAMS: {
      auto s = e.getCarParams();
      fprintf(stderr, "car %s\n", s.getCarFingerprint().cStr());
      break;
    }
    case E::CAR_STATE: {
      auto s = e.getCarState();
      add("cs", {t, v * s.getCanValid(), s.getVEgo(), s.getSteeringAngleDeg(), s.getSteeringTorque(),
                 double(s.getSteeringPressed()), double(s.getLeftBlinker() || s.getRightBlinker())});
      break;
    }
    case E::CONTROLS_STATE: {
      auto c = e.getControlsState();
      auto l = c.getLateralControlState();
      if (!l.isTorqueState())
        break;
      auto s = l.getTorqueState();
      add("ctrl", {t, v, double(s.getVersion()), double(s.getActive()), c.getDesiredCurvature(),
                   double(c.getLateralPlanMonoTime()), s.getDesiredLateralAccel(), s.getActualLateralAccel(),
                   s.getOutput(), double(s.getSaturated())});
      break;
    }
    case E::CAR_CONTROL: {
      auto c = e.getCarControl();
      auto w = c.getAngularVelocity();
      add("cc", {t, v, double(c.getLatActive()), w.size() == 3 ? w[2] : NAN, c.getActuators().getTorque()});
      break;
    }
    case E::CAR_OUTPUT:
      add("co", {t, v, e.getCarOutput().getActuatorsOutput().getTorque()});
      break;
    case E::MODEL_V2: {
      auto m = e.getModelV2();
      auto l = m.getLaneLines();
      auto p = m.getLaneLineProbs();
      if (l.size() != 4 || p.size() != 4)
        break;
      auto a = m.getPosition();
      add("model", {t, v, m.getAction().getDesiredCurvature(), double(int(m.getMeta().getLaneChangeState())), p[1],
                    p[2], y(a, 15), y(l[1], 15), y(l[2], 15), y(a, 35), y(l[1], 35), y(l[2], 35),
                    double(m.getFrameId()), double(m.getTimestampEof())});
      break;
    }
    case E::NARROW_ROAD_ENCODE_IDX: {
      auto a = e.getNarrowRoadEncodeIdx();
      add("frame", {t, double(a.getTimestampEof()), double(a.getSegmentNum()), double(a.getSegmentId())});
      break;
    }
    case E::USER_BOOKMARK:
    case E::BOOKMARK_BUTTON:
      add("book", {t});
      break;
    case E::LATERAL_DELAY: {
      auto a = e.getLateralDelay();
      add("delay", {t, v, a.getLateralDelay(), double(int(a.getStatus()))});
      break;
    }
    default:
      break;
    }
  }
  for (auto p : out)
    if (fclose(p.second))
      return 2;
}

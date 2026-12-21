// Offline MoveIt scene check. No ROS node, controller, network or hardware plugin.
#include <fstream>
#include <iostream>
#include <moveit/planning_scene/planning_scene.h>
#include <srdfdom/model.h>
#include <urdf_parser/urdf_parser.h>

using Pose = Eigen::Isometry3d;
using Box = shapes::Box;

Pose position(double x, double y, double z) {
  Pose p = Pose::Identity();
  p.translation() = Eigen::Vector3d(x, y, z);
  return p;
}

int main(int argc, char **argv) {
  if (argc != 3)
    return 2;
  auto urdf = urdf::parseURDFFile(argv[1]);
  auto srdf = std::make_shared<srdf::Model>();
  if (!urdf || !srdf->initFile(*urdf, argv[2]))
    return 2;
  auto model = std::make_shared<moveit::core::RobotModel>(urdf, srdf);
  planning_scene::PlanningScene scene(model);
  auto &q = scene.getCurrentStateNonConst();
  q.setToDefaultValues();
  auto world = scene.getWorldNonConst();
  std::string name;
  int n;
  double x, y, z, a, b, c;
  if (!(std::cin >> n) || n < 8 || model->getLinkModelsWithCollisionGeometry().size() < 23)
    return 2;
  for (int i = 0; i < n; ++i) {
    if (!(std::cin >> name >> x >> y >> z >> a >> b >> c))
      return 2;
    world->addToObject(name, std::make_shared<Box>(a, b, c), position(x, y, z));
  }
  // Same conservative wrist camera hull as the seven-step hand sweep.
  q.attachBody("camera", position(0, 0, .035), {std::make_shared<Box>(.2, .2, .16)}, {Pose::Identity()},
               std::set<std::string>{"openarm_left_hand", "openarm_left_link7",
                                     "openarm_left_right_finger", "openarm_left_left_finger"},
               "openarm_left_hand");
  int count = 0;
  double width;
  double sx, sy, sz, length, thickness, height, yaw;
  if (!(std::cin >> width >> sx >> sy >> sz >> length >> thickness >> height >> yaw))
    return 2;
  Pose seam = position(sx, sy, sz);
  seam.linear() = Eigen::AngleAxisd(yaw * M_PI / 180., Eigen::Vector3d::UnitZ()).toRotationMatrix();
  Pose body = Pose::Identity();
  Eigen::Matrix3d base;
  base << 0, 0, 1, 0, -1, 0, 1, 0, 0;
  body.linear() = (seam.linear() * base).transpose();
  body.translation() = Eigen::Vector3d(0, 0, .007) - body.linear() * seam.translation();
  auto packet = std::make_shared<Box>(width, .136, height);
  auto side_edge = std::make_shared<Box>(length, thickness, height);
  std::string previous;
  double t;
  while (std::cin >> name >> t) {
    for (const std::string side : {"left", "right"})
      for (int j = 1; j <= 8; ++j) {
        double angle;
        if (!(std::cin >> angle) || !std::isfinite(angle))
          return 2;
        q.setVariablePosition(
            "openarm_" + side + (j == 8 ? "_finger_joint1" : "_joint" + std::to_string(j)), angle);
      }
    if (name != previous) {
      world->removeObject("pouch");
      world->removeObject("seal");
      if (q.hasAttachedBody("seal"))
        q.clearAttachedBody("seal");
      if (q.hasAttachedBody("pouch"))
        q.clearAttachedBody("pouch");
      if (!(std::cin >> x >> y >> z))
        return 2;
      if (name == "OUT" || name == "LIFT") {
        q.attachBody("pouch", body, {packet}, {Pose::Identity()}, std::set<std::string>{},
                     "openarm_right_hand_tcp");
        q.attachBody("seal", body * seam, {side_edge}, {Pose::Identity()},
                     std::set<std::string>{"openarm_right_right_finger", "openarm_right_left_finger"},
                     "openarm_right_hand_tcp");
      } else {
        world->addToObject("pouch", packet, position(x, y, z));
        world->addToObject("seal", side_edge, position(x, y, z) * seam);
      }
      auto &acm = scene.getAllowedCollisionMatrixNonConst();
      acm.setEntry("pouch", "feed", name == "LIFT");
      acm.setEntry("seal", "feed", name == "LIFT");
      acm.setEntry("pouch", "seal", true);
      for (const std::string finger : {"openarm_right_right_finger", "openarm_right_left_finger"})
        acm.setEntry("seal", finger,
                     name == "CLOSE" || name == "RELEASE" || name == "LIFT" || name == "OUT");
      previous = name;
    }
    q.update();
    collision_detection::CollisionRequest req;
    collision_detection::CollisionResult res;
    req.contacts = true;
    req.max_contacts = 8;
    scene.checkCollision(req, res, q);
    if (!q.satisfiesBounds(1e-6) || res.collision) {
      std::cerr << "Rejected " << name << " at " << t << " s, bounds=" << q.satisfiesBounds(1e-6)
                << "\n";
      std::cerr << q.getGlobalLinkTransform("openarm_right_hand_tcp").matrix() << "\n"
                << q.getGlobalLinkTransform("openarm_right_left_finger").matrix() << "\n";
      std::cerr << "width " << width << " xyz " << x << " " << y << " " << z << "\n";
      for (const auto &item : res.contacts)
        std::cerr << item.first.first << " / " << item.first.second << "\n";
      return 1;
    }
    ++count;
  }
  if (!std::cin.eof() || previous != "LOWER")
    return 2;
  std::cout << "checked " << count << "\n";
}

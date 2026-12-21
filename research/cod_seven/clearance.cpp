// Offline MoveIt/FCL scene. Does not create an rclcpp context, node or controller.
#include <cmath>
#include <iostream>
#include <moveit/planning_scene/planning_scene.h>
#include <set>
#include <srdfdom/model.h>
#include <string>
#include <urdf_parser/urdf_parser.h>
#include <vector>

using Pose = Eigen::Isometry3d;
using Box = shapes::Box;

static Pose pose(const double *row) {
  Pose p = Pose::Identity();
  p.translation() = Eigen::Map<const Eigen::Vector3d>(row);
  p.linear() = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(row + 3);
  return p;
}

int main(int argc, char **argv) {
  std::ios::sync_with_stdio(false);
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
  auto &acm = scene.getAllowedCollisionMatrixNonConst();
  int count, frames, bands;
  if (!(std::cin >> count >> frames >> bands) || count < 1 || frames < 1 ||
      (bands != 0 && bands != 7) || model->getLinkModelsWithCollisionGeometry().size() < 23)
    return 2;
  for (int i = 0; i < count; ++i) {
    std::string name;
    double x, y, z, row[12];
    if (!(std::cin >> name >> x >> y >> z))
      return 2;
    for (double &a : row)
      if (!(std::cin >> a))
        return 2;
    world->addToObject(name, std::make_shared<Box>(x, y, z), pose(row));
  }
  if (std::cin.get() != '\n')
    return 2;
  Pose wrist = Pose::Identity();
  wrist.translation().z() = .035;
  q.attachBody("camera", wrist, {std::make_shared<Box>(.2, .2, .16)}, {Pose::Identity()},
               std::set<std::string>{"openarm_left_hand", "openarm_left_link7",
                                     "openarm_left_right_finger", "openarm_left_left_finger"},
               "openarm_left_hand");
  // The seven free band poses come from PhysX, not a tool attachment.
  // Check robot-world and self contacts. World-world contacts are outside MoveIt.
  std::vector<std::string> ids;
  for (int i = 0; i < bands; ++i) {
    const std::string name = "packet_band" + std::to_string(i);
    ids.push_back(name);
    world->addToObject(name, std::make_shared<Box>(.014, .118, .024), Pose::Identity());
    for (const std::string finger : {"openarm_right_right_finger", "openarm_right_left_finger"})
      acm.setEntry(name, finger, true);
  }
  std::vector<int> joints;
  for (const std::string side : {"left", "right"}) {
    for (int j = 1; j <= 7; ++j)
      joints.push_back(model->getVariableIndex("openarm_" + side + "_joint" + std::to_string(j)));
  }
  joints.push_back(model->getVariableIndex("openarm_right_finger_joint1"));
  auto lf = model->getVariableIndex("openarm_left_finger_joint1");
  collision_detection::CollisionRequest req;
  req.contacts = true;
  req.max_contacts = 1024;
  req.max_contacts_per_pair = 1;
  // Each native float64 row has L7, R7, one right finger, and a world
  // translation plus row-major 3x3 rotation for each packet band.
  static_assert(sizeof(double) == 8);
  std::vector<double> row(15 + 12 * bands);
  for (int frame = 0; frame < frames; ++frame) {
    if (!std::cin.read(reinterpret_cast<char *>(row.data()), sizeof(double) * row.size()))
      return 2;
    for (double a : row)
      if (!std::isfinite(a))
        return 2;
    for (int i = 0; i < bands; ++i)
      if (!world->setObjectPose(ids[i], pose(&row[15 + i * 12])))
        return 2;
    for (size_t i = 0; i < joints.size(); ++i)
      q.setVariablePosition(joints[i], row[i]);
    for (int grip : {0, 44}) {
      q.setVariablePosition(lf, .001 * grip);
      q.update();
      if (!q.satisfiesBounds(1e-6)) {
        for (auto j : model->getActiveJointModels())
          if (!q.satisfiesBounds(j, 1e-6))
            std::cout << "BOUND " << frame << ' ' << grip << ' ' << j->getName() << " bounds\n";
      }
      collision_detection::CollisionResult res;
      scene.checkCollision(req, res, q);
      if (res.collision && res.contacts.empty())
        return 3;
      for (const auto &item : res.contacts)
        std::cout << "HIT " << frame << ' ' << grip << ' ' << item.first.first << ' '
                  << item.first.second << '\n';
    }
  }
  if (std::cin.peek() != EOF)
    return 2;
  std::cout << "CHECKED " << frames * 2 << '\n';
}

#include <algorithm>
#include <cmath>
#include <iostream>

#include <OgreCamera.h>
#include <OgreViewport.h>
#include <pluginlib/class_list_macros.hpp>
#include <rviz_common/properties/float_property.hpp>
#include <rviz_default_plugins/view_controllers/orbit/orbit_view_controller.hpp>

namespace openarm
{
class Shoulder : public rviz_default_plugins::view_controllers::OrbitViewController
{
public:
  Shoulder()
  {
    focal_ = new rviz_common::properties::FloatProperty(
      "Focal ratio", 0.5f, "Focal length divided by horizontal aperture", this);
    focal_->setMin(0.01f);
  }

  void update(float dt, float ros_dt) override
  {
    OrbitViewController::update(dt, ros_dt);
    const auto * viewport = camera_->getViewport();
    if (!viewport) {
      return;
    }
    const int width = viewport->getActualWidth();
    const int height = viewport->getActualHeight();
    if (width <= 0 || height <= 0) {
      return;
    }
    // Fit the same pinhole image in the middle of the resizable RViz panel.
    const float fx = std::min(float(width), height * 16.0f / 9.0f) * focal_->getFloat();
    const float fovy = 2.0f * std::atan(height / (2.0f * fx));
    if (std::abs(camera_->getFOVy().valueRadians() - fovy) > 1e-6f) {
      camera_->setFOVy(Ogre::Radian(fovy));
      std::clog << "OpenArm shoulder viewport " << width << "x" << height
                << " focal_px=" << fx << " eye=" << camera_->getDerivedPosition()
                << " direction=" << camera_->getDerivedDirection() << std::endl;
    }
  }

private:
  rviz_common::properties::FloatProperty * focal_;
};
}  // namespace openarm

PLUGINLIB_EXPORT_CLASS(openarm::Shoulder, rviz_common::ViewController)

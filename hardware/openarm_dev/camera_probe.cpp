// Read RGB-D through the archived SDK; never reset devices or update firmware.
#include <librealsense2/rs.hpp>
#include <nlohmann/json.hpp>
#include <cstdint>
#include <iostream>

int main() {
  nlohmann::json result;
  result["sdk_api_version"] = RS2_API_VERSION;
  result["cameras"] = nlohmann::json::array();
  bool success = true;
  try {
    rs2::context context;
    auto devices = context.query_devices();
    if (devices.size() == 0) success = false;
    for (auto device : devices) {
      nlohmann::json camera;
      camera["name"] = device.get_info(RS2_CAMERA_INFO_NAME);
      camera["serial"] = device.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER);
      camera["firmware"] = device.get_info(RS2_CAMERA_INFO_FIRMWARE_VERSION);
      camera["usb"] = device.get_info(RS2_CAMERA_INFO_USB_TYPE_DESCRIPTOR);
      try {
        rs2::pipeline pipeline(context);
        rs2::config config;
        config.enable_device(camera["serial"].get<std::string>());
        config.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_RGB8, 15);
        config.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, 15);
        pipeline.start(config);
        camera["frames"] = nlohmann::json::array();
        unsigned long long last_depth = 0, last_color = 0;
        for (int i = 0; i < 10; ++i) {
          auto frames = pipeline.wait_for_frames(10000);
          auto color = frames.get_color_frame();
          auto depth = frames.get_depth_frame();
          if (!color || !depth || (i && (depth.get_frame_number() <= last_depth ||
                                         color.get_frame_number() <= last_color)))
            throw std::runtime_error("Missing or non-advancing RGB-D frames");
          auto pixels = static_cast<const std::uint16_t*>(depth.get_data());
          std::size_t valid = 0;
          for (std::size_t j = 0; j < depth.get_data_size() / 2; ++j)
            if (pixels[j]) ++valid;
          if (!valid) throw std::runtime_error("Depth frame has no valid samples");
          camera["frames"].push_back({{"color_number", color.get_frame_number()},
                                      {"depth_number", depth.get_frame_number()},
                                      {"color_timestamp_ms", color.get_timestamp()},
                                      {"depth_timestamp_ms", depth.get_timestamp()},
                                      {"color_bytes", color.get_data_size()},
                                      {"depth_bytes", depth.get_data_size()},
                                      {"valid_depth_pixels", valid}});
          last_depth = depth.get_frame_number(); last_color = color.get_frame_number();
        }
        pipeline.stop();
        camera["rgbd_verified"] = true;
      } catch (const std::exception& error) {
        camera["rgbd_verified"] = false; camera["error"] = error.what(); success = false;
      }
      result["cameras"].push_back(camera);
    }
  } catch (const std::exception& error) {
    result["error"] = error.what(); success = false;
  }
  result["all_rgbd_verified"] = success;
  std::cout << result.dump(2) << std::endl;
  return success ? 0 : 1;
}

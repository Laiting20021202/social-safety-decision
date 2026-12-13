// Read RGB-D through the archived SDK; never reset devices or update firmware.
#include <librealsense2/rs.hpp>
#include <nlohmann/json.hpp>
#include <cstdint>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <set>
#include <iostream>

int main(int argc, char** argv) {
  std::string output_directory;
  std::set<std::string> requested, found;
  const auto usage = "Usage: camera_probe [--output DIRECTORY] --serial SDK_SERIAL [--serial SDK_SERIAL ...]\n";
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--help") { std::cout << usage; return 0; }
    if ((flag != "--output" && flag != "--serial") || i + 1 >= argc || !argv[i + 1][0]) {
      std::cerr << usage; return 2;
    }
    if (flag == "--output") output_directory = argv[++i];
    else requested.insert(argv[++i]);
  }
  if (requested.empty()) { std::cerr << usage; return 2; }
  nlohmann::json result;
  result["sdk_api_version"] = RS2_API_VERSION;
  result["cameras"] = nlohmann::json::array();
  bool success = true;
  try {
    if (!output_directory.empty()) std::filesystem::create_directories(output_directory);
    rs2::context context;
    auto devices = context.query_devices();
    if (devices.size() == 0) success = false;
    for (auto device : devices) {
      std::string serial;
      try { serial = device.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER); }
      catch (const std::exception& error) {
        result["unreadable_candidates"].push_back(error.what()); continue;
      }
      if (!requested.count(serial)) continue;
      found.insert(serial);
      nlohmann::json camera;
      camera["name"] = device.get_info(RS2_CAMERA_INFO_NAME);
      camera["serial"] = device.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER);
      camera["firmware"] = device.get_info(RS2_CAMERA_INFO_FIRMWARE_VERSION);
      camera["usb"] = device.get_info(RS2_CAMERA_INFO_USB_TYPE_DESCRIPTOR);
      camera["physical_port"] = device.get_info(RS2_CAMERA_INFO_PHYSICAL_PORT);
      camera["product_id"] = device.get_info(RS2_CAMERA_INFO_PRODUCT_ID);
      if (device.supports(RS2_CAMERA_INFO_FIRMWARE_UPDATE_ID))
        camera["firmware_update_id"] = device.get_info(RS2_CAMERA_INFO_FIRMWARE_UPDATE_ID);
      try {
        rs2::pipeline pipeline(context);
        rs2::config config;
        config.enable_device(camera["serial"].get<std::string>());
        config.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_RGB8, 15);
        config.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, 15);
        pipeline.start(config);
        const auto settle_until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < settle_until) pipeline.wait_for_frames(3000);
        camera["settle_seconds"] = 5;
        camera["frames"] = nlohmann::json::array();
        unsigned long long last_depth = 0, last_color = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        int repeated = 0;
        for (int attempt = 0; camera["frames"].size() < 10 && attempt < 100 &&
                              std::chrono::steady_clock::now() < deadline; ++attempt) {
          auto frames = pipeline.wait_for_frames(3000);
          auto color = frames.get_color_frame();
          auto depth = frames.get_depth_frame();
          if (!color || !depth) continue;
          // A synchronized frameset can retain the previous color/depth exposure.
          if (!camera["frames"].empty() && (depth.get_frame_number() <= last_depth ||
                                           color.get_frame_number() <= last_color)) {
            ++repeated; continue;
          }
          auto pixels = static_cast<const std::uint16_t*>(depth.get_data());
          std::size_t valid = 0;
          for (std::size_t j = 0; j < depth.get_data_size() / 2; ++j)
            if (pixels[j]) ++valid;
          if (!valid) continue;
          camera["color_format"] = rs2_format_to_string(color.get_profile().format());
          camera["color_stride_bytes"] = color.get_stride_in_bytes();
          camera["frames"].push_back({{"color_number", color.get_frame_number()},
                                      {"depth_number", depth.get_frame_number()},
                                      {"color_timestamp_ms", color.get_timestamp()},
                                      {"depth_timestamp_ms", depth.get_timestamp()},
                                      {"color_bytes", color.get_data_size()},
                                      {"depth_bytes", depth.get_data_size()},
                                      {"valid_depth_pixels", valid}});
          last_depth = depth.get_frame_number(); last_color = color.get_frame_number();
          if (camera["frames"].size() == 10 && !output_directory.empty()) {
            const std::string prefix = "camera-" + std::to_string(result["cameras"].size());
            camera["color_file"] = prefix + "-color.ppm";
            camera["depth_file"] = prefix + "-depth.pgm";
            std::ofstream rgb(std::filesystem::path(output_directory) /
                              camera["color_file"].get<std::string>(), std::ios::binary);
            rgb << "P6\n" << color.get_width() << ' ' << color.get_height() << "\n255\n";
            const auto bytes = static_cast<const char*>(color.get_data());
            for (int row = 0; row < color.get_height(); ++row)
              rgb.write(bytes + row * color.get_stride_in_bytes(), color.get_width() * 3);
            std::ofstream pgm(std::filesystem::path(output_directory) /
                              camera["depth_file"].get<std::string>(), std::ios::binary);
            pgm << "P5\n" << depth.get_width() << ' ' << depth.get_height() << "\n65535\n";
            for (int row = 0; row < depth.get_height(); ++row) {
              const auto data = reinterpret_cast<const std::uint16_t*>(
                  static_cast<const char*>(depth.get_data()) + row * depth.get_stride_in_bytes());
              for (int column = 0; column < depth.get_width(); ++column) {
                const char value[] = {static_cast<char>(data[column] >> 8),
                                      static_cast<char>(data[column] & 255)};
                pgm.write(value, 2);
              }
            }
            if (!rgb || !pgm) throw std::runtime_error("Could not save the RGB-D preview");
          }
        }
        camera["active_rgb_options"] = nlohmann::json::object();
        for (auto sensor : pipeline.get_active_profile().get_device().query_sensors()) {
          if (!sensor.supports(RS2_OPTION_ENABLE_AUTO_WHITE_BALANCE)) continue;
          for (auto option : {RS2_OPTION_ENABLE_AUTO_EXPOSURE, RS2_OPTION_EXPOSURE,
                              RS2_OPTION_GAIN, RS2_OPTION_ENABLE_AUTO_WHITE_BALANCE,
                              RS2_OPTION_WHITE_BALANCE, RS2_OPTION_POWER_LINE_FREQUENCY})
            if (sensor.supports(option))
              camera["active_rgb_options"][rs2_option_to_string(option)] = sensor.get_option(option);
        }
        pipeline.stop();
        camera["repeated_framesets_skipped"] = repeated;
        if (camera["frames"].size() != 10)
          throw std::runtime_error("Did not receive ten advancing valid RGB-D pairs within the bounded probe");
        camera["rgbd_verified"] = true;
      } catch (const std::exception& error) {
        camera["rgbd_verified"] = false; camera["error"] = error.what(); success = false;
      }
      result["cameras"].push_back(camera);
    }
    if (!requested.empty() && found != requested) success = false;
  } catch (const std::exception& error) {
    result["error"] = error.what(); success = false;
  }
  result["all_rgbd_verified"] = success;
  result["requested_sdk_serials"] = requested;
  std::cout << result.dump(2) << std::endl;
  return success ? 0 : 1;
}

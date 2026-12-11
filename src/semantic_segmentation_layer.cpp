/*********************************************************************
 *
 * Software License Agreement
 *
 *  Copyright (c) 2026, robot.com
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions
 *  are met:
 *
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above
 *     copyright notice, this list of conditions and the following
 *     disclaimer in the documentation and/or other materials provided
 *     with the distribution.
 *   * Neither the name of robot.com nor the names of its
 *     contributors may be used to endorse or promote products derived
 *     from this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 *  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 *  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 *  FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 *  COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 *  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 *  BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 *  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 *  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 *  ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 *
 * Authors: Pedro Gonzalez (pedro@robot.com)
 *          Johan Solarte (jsolarte@robot.com)
 *********************************************************************/
#include "semantic_segmentation_layer/semantic_segmentation_layer.hpp"

#include <algorithm>

#include "nav2_costmap_2d/costmap_math.hpp"
#include "nav2_costmap_2d/footprint.hpp"
#include "nav2_ros_common/qos_profiles.hpp"
#include "rclcpp/parameter_events_filter.hpp"

using nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE;
using nav2_costmap_2d::LETHAL_OBSTACLE;
using nav2_costmap_2d::NO_INFORMATION;

namespace semantic_segmentation_layer {

SemanticSegmentationLayer::SemanticSegmentationLayer() {}

// This method is called at the end of plugin initialization.
// It contains ROS parameter(s) declaration and initialization
// of need_recalculation_ variable.
void SemanticSegmentationLayer::onInitialize()
{
  current_ = true;
  was_reset_ = false;
  auto node = node_.lock();
  if (!node)
  {
    throw std::runtime_error{"Failed to lock node"};
  }
  std::string segmentation_topic, confidence_topic, pointcloud_topic, labels_topic;
  std::vector<std::string> class_types_string;
  double max_obstacle_distance, min_obstacle_distance, observation_keep_time, transform_tolerance,
    expected_update_rate, tile_map_decay_time;
  bool track_unknown_space, visualize_tile_map;

  // Jazzy's Layer no longer records declared names (no declareParameter/local_params_),
  // so keep our own list: the parameters callback runs on the costmap node and sees
  // every other layer's parameters too.
  auto declareOwned = [&](const std::string& full_name, const rclcpp::ParameterValue& value) {
    nav2::declare_parameter_if_not_declared(node, full_name, value);
    owned_params_.insert(full_name);
  };

  declareOwned(name_ + "." + "enabled", rclcpp::ParameterValue(true));
  declareOwned(name_ + "." + "combination_method", rclcpp::ParameterValue(1));
  declareOwned(name_ + "." + "observation_sources", rclcpp::ParameterValue(std::string("")));
  declareOwned(name_ + "." + "publish_debug_topics", rclcpp::ParameterValue(false));
  declareOwned(name_ + "." + "use_approximate_time_sync", rclcpp::ParameterValue(true));
  declareOwned(name_ + "." + "sensor_data_depth", rclcpp::ParameterValue(10));
  declareOwned(name_ + "." + "clear_tile_maps_on_reset", rclcpp::ParameterValue(false));
  declareOwned(name_ + "." + "clear_decayed_tiles", rclcpp::ParameterValue(false));

  node->get_parameter(name_ + "." + "enabled", enabled_);
  node->get_parameter(name_ + "." + "combination_method", combination_method_);
  node->get_parameter(name_ + "." + "use_approximate_time_sync", use_approximate_time_sync_);
  node->get_parameter(name_ + "." + "sensor_data_depth", sensor_data_depth_);
  node->get_parameter(name_ + "." + "clear_tile_maps_on_reset", clear_tile_maps_on_reset_);
  node->get_parameter(name_ + "." + "clear_decayed_tiles", clear_decayed_tiles_);
  node->get_parameter("track_unknown_space", track_unknown_space);
  node->get_parameter("transform_tolerance", transform_tolerance);  

  global_frame_ = layered_costmap_->getGlobalFrameID();
  rolling_window_ = layered_costmap_->isRolling();

  if (track_unknown_space) {
    default_value_ = NO_INFORMATION;
  } else {
    default_value_ = nav2_costmap_2d::FREE_SPACE;
  }

  matchSize();

  node->get_parameter(name_ + "." + "observation_sources", topics_string_);

  // now we need to split the topics based on whitespace which we can use a stringstream for
  std::stringstream ss(topics_string_);

  std::string source;

  while (ss >> source) {
    declareOwned(name_ + "." + source + "." + "segmentation_topic", rclcpp::ParameterValue(""));
    declareOwned(name_ + "." + source + "." + "confidence_topic", rclcpp::ParameterValue(""));
    declareOwned(name_ + "." + source + "." + "labels_topic", rclcpp::ParameterValue(""));
    declareOwned(name_ + "." + source + "." + "pointcloud_topic", rclcpp::ParameterValue(""));
    declareOwned(name_ + "." + source + "." + "observation_persistence", rclcpp::ParameterValue(0.0));
    declareOwned(name_ + "." + source + "." + "expected_update_rate", rclcpp::ParameterValue(0.0));
    declareOwned(name_ + "." + source + "." + "class_types", rclcpp::ParameterValue(std::vector<std::string>({})));
    declareOwned(name_ + "." + source + "." + "max_obstacle_distance", rclcpp::ParameterValue(5.0));
    declareOwned(name_ + "." + source + "." + "min_obstacle_distance", rclcpp::ParameterValue(0.3));
    declareOwned(name_ + "." + source + "." + "tile_map_decay_time", rclcpp::ParameterValue(5.0));
    declareOwned(name_ + "." + source + "." + "visualize_tile_map", rclcpp::ParameterValue(false));
    declareOwned(name_ + "." + source + "." + "use_cost_selection", rclcpp::ParameterValue(true));
    declareOwned(name_ + "." + source + "." + "camera_horizontal_fov", rclcpp::ParameterValue(1.52));
    declareOwned(name_ + "." + source + "." + "camera_vertical_fov", rclcpp::ParameterValue(1.01));
    declareOwned(name_ + "." + source + "." + "fov_decay_time", rclcpp::ParameterValue(-1.0));
    declareOwned(name_ + "." + source + "." + "outside_fov_decay_time", rclcpp::ParameterValue(-1.0));
    declareOwned(name_ + "." + source + "." + "visualize_frustum_fov", rclcpp::ParameterValue(false));

    node->get_parameter(name_ + "." + source + "." + "segmentation_topic", segmentation_topic);
    node->get_parameter(name_ + "." + source + "." + "confidence_topic", confidence_topic);
    node->get_parameter(name_ + "." + source + "." + "labels_topic", labels_topic);
    node->get_parameter(name_ + "." + source + "." + "pointcloud_topic", pointcloud_topic);
    node->get_parameter(name_ + "." + source + "." + "observation_persistence", observation_keep_time);
    node->get_parameter(name_ + "." + source + "." + "expected_update_rate", expected_update_rate);
    node->get_parameter(name_ + "." + source + "." + "class_types", class_types_string);
    node->get_parameter(name_ + "." + source + "." + "max_obstacle_distance", max_obstacle_distance);
    node->get_parameter(name_ + "." + source + "." + "min_obstacle_distance", min_obstacle_distance);
    node->get_parameter(name_ + "." + source + "." + "tile_map_decay_time", tile_map_decay_time);
    node->get_parameter(name_ + "." + source + "." + "visualize_tile_map", visualize_tile_map);
    bool use_cost_selection = true;
    node->get_parameter(name_ + "." + source + "." + "use_cost_selection", use_cost_selection);
    double camera_h_fov, camera_v_fov, fov_decay_time, outside_fov_decay_time;
    node->get_parameter(name_ + "." + source + "." + "camera_horizontal_fov", camera_h_fov);
    node->get_parameter(name_ + "." + source + "." + "camera_vertical_fov", camera_v_fov);
    node->get_parameter(name_ + "." + source + "." + "fov_decay_time", fov_decay_time);
    node->get_parameter(name_ + "." + source + "." + "outside_fov_decay_time", outside_fov_decay_time);
    bool visualize_frustum_fov = false;
    node->get_parameter(name_ + "." + source + "." + "visualize_frustum_fov", visualize_frustum_fov);
    if (class_types_string.empty())
    {
      RCLCPP_ERROR(logger_, "no class types defined for source %s. Segmentation plugin cannot work this way", source.c_str());
      exit(-1);
    }
    
    std::unordered_map<std::string, CostHeuristicParams> class_map;

    // Build class_type to class_names mapping for the buffer
    std::unordered_map<std::string, std::vector<std::string>> class_type_to_names;
    for (auto& class_type : class_types_string)
    {
      std::vector<std::string> classes_ids;
      declareOwned(name_ + "." + source + "." + class_type + ".classes", rclcpp::ParameterValue(std::vector<std::string>({})));
      declareOwned(name_ + "." + source + "." + class_type + ".base_cost", rclcpp::ParameterValue(0));
      declareOwned(name_ + "." + source + "." + class_type + ".max_cost", rclcpp::ParameterValue(0));
      declareOwned(name_ + "." + source + "." + class_type + ".mark_confidence", rclcpp::ParameterValue(0));
      declareOwned(name_ + "." + source + "." + class_type + ".samples_to_max_cost", rclcpp::ParameterValue(0));
      declareOwned(name_ + "." + source + "." + class_type + ".dominant_priority", rclcpp::ParameterValue(false));
      
      node->get_parameter(name_ + "." + source + "." + class_type + ".classes", classes_ids);
      if (classes_ids.empty())
      {
        RCLCPP_ERROR(logger_, "no classes defined on type %s", class_type.c_str());
        continue;
      }
      
      // Store the mapping for the buffer
      class_type_to_names[class_type] = classes_ids;
      
      CostHeuristicParams cost_params;
      node->get_parameter(name_ + "." + source + "." + class_type + ".base_cost", cost_params.base_cost);
      node->get_parameter(name_ + "." + source + "." + class_type + ".max_cost", cost_params.max_cost);
      node->get_parameter(name_ + "." + source + "." + class_type + ".mark_confidence", cost_params.mark_confidence);
      node->get_parameter(name_ + "." + source + "." + class_type + ".samples_to_max_cost", cost_params.samples_to_max_cost);
      node->get_parameter(name_ + "." + source + "." + class_type + ".dominant_priority", cost_params.dominant_priority);
      
      for (auto& class_id : classes_ids)
      {
        class_map.insert(std::pair<std::string, CostHeuristicParams>(class_id, cost_params));
      }
    }

    if (class_map.empty())
    {
      RCLCPP_ERROR(logger_, "No classes defined for source %s. Segmentation plugin cannot work this way", source.c_str());
      exit(-1);
    }

    //sensor data subscriptions
    auto sub_opt = rclcpp::SubscriptionOptions();
    sub_opt.callback_group = callback_group_;
    const auto custom_qos_profile = nav2::qos::SensorDataQoS(sensor_data_depth_);

    // label info subscription
    rclcpp::SubscriptionOptionsWithAllocator<std::allocator<void>> tl_sub_opt;
    tl_sub_opt.use_intra_process_comm = rclcpp::IntraProcessSetting::Disable;
    tl_sub_opt.callback_group = callback_group_;
    rclcpp::QoS tl_qos_profile = nav2::qos::LatchedSubscriptionQoS(5);

    auto segmentation_buffer = std::make_shared<semantic_segmentation_layer::SegmentationBuffer>(
      node, source, class_types_string, class_map, class_type_to_names, observation_keep_time, expected_update_rate, max_obstacle_distance,
      min_obstacle_distance, *tf_, global_frame_, "",
      tf2::durationFromSec(transform_tolerance), getResolution(), tile_map_decay_time, visualize_tile_map,
      use_cost_selection,
      camera_h_fov, camera_v_fov, fov_decay_time, outside_fov_decay_time, visualize_frustum_fov);

    segmentation_buffers_.push_back(segmentation_buffer);

    // Kilted+ takes rclcpp::QoS directly; pre-Kilted needs rmw_qos_profile_t and a
    // LifecycleNode shared_ptr. SubFilter and SUB_QOS hide the version split.
#if RCLCPP_VERSION_GTE(29, 6, 0)
    auto& sub_node = node;
#define SUB_QOS(q) (q)
#else
    auto sub_node = std::static_pointer_cast<rclcpp_lifecycle::LifecycleNode>(node);
#define SUB_QOS(q) ((q).get_rmw_qos_profile())
#endif

    auto semantic_segmentation_sub = std::make_shared<SubFilter<sensor_msgs::msg::Image>>(
        sub_node, segmentation_topic, SUB_QOS(custom_qos_profile), sub_opt);
    semantic_segmentation_sub->unsubscribe();
    semantic_segmentation_subs_.push_back(semantic_segmentation_sub);

    auto label_info_sub = std::make_shared<SubFilter<vision_msgs::msg::LabelInfo>>(
        sub_node, labels_topic, SUB_QOS(tl_qos_profile), tl_sub_opt);
    label_info_sub->registerCallback(std::bind(&SemanticSegmentationLayer::labelinfoCb, this, std::placeholders::_1, segmentation_buffers_.back()));
    label_info_sub->unsubscribe();
    label_info_subs_.push_back(label_info_sub);

    auto pointcloud_sub = std::make_shared<SubFilter<sensor_msgs::msg::PointCloud2>>(
      sub_node, pointcloud_topic, SUB_QOS(custom_qos_profile), sub_opt);
    pointcloud_sub->unsubscribe();
    pointcloud_subs_.push_back(pointcloud_sub);

    auto pointcloud_tf_sub = std::make_shared<tf2_ros::MessageFilter<sensor_msgs::msg::PointCloud2>>(
      *pointcloud_subs_.back(), *tf_, global_frame_, sensor_data_depth_,
      node->get_node_logging_interface(),
      node->get_node_clock_interface(),
      tf2::durationFromSec(transform_tolerance));
    pointcloud_tf_subs_.push_back(pointcloud_tf_sub);

    if(!confidence_topic.empty())
    {
      auto semantic_segmentation_confidence_sub = std::make_shared<SubFilter<sensor_msgs::msg::Image>>(
          sub_node, confidence_topic, SUB_QOS(custom_qos_profile), sub_opt);
      semantic_segmentation_confidence_sub->unsubscribe();
      semantic_segmentation_confidence_subs_.push_back(semantic_segmentation_confidence_sub);
      if (use_approximate_time_sync_)
      {
        auto segm_conf_pc_approx_sync = std::make_shared<ApproxSync3>(
          ApproxSyncPolicy3(sensor_data_depth_),
          *semantic_segmentation_subs_.back(), *semantic_segmentation_confidence_subs_.back(),
          *pointcloud_tf_subs_.back());
        segm_conf_pc_approx_sync->setMaxIntervalDuration(rclcpp::Duration(0, 100000000));
        segm_conf_pc_approx_sync->registerCallback(std::bind(
          &SemanticSegmentationLayer::syncSegmConfPointcloudCb, this,
          std::placeholders::_1, std::placeholders::_2,
          std::placeholders::_3, segmentation_buffers_.back()));
        segm_conf_pc_notifiers_.push_back(segm_conf_pc_approx_sync);
        RCLCPP_INFO(
          logger_, "Confidence is enabled for source %s (using ApproximateTime sync)",
          source.c_str());
      }
      else
      {
#if RCLCPP_VERSION_GTE(29, 6, 0)
        // Kilted+ message_filters::TimeSynchronizer takes queue_size first.
        auto segm_conf_pc_sync = std::make_shared<ExactSync3>(
          sensor_data_depth_,
          *semantic_segmentation_subs_.back(), *semantic_segmentation_confidence_subs_.back(),
          *pointcloud_tf_subs_.back());
#else
        auto segm_conf_pc_sync = std::make_shared<ExactSync3>(
          *semantic_segmentation_subs_.back(), *semantic_segmentation_confidence_subs_.back(),
          *pointcloud_tf_subs_.back(), sensor_data_depth_);
#endif
        segm_conf_pc_sync->registerCallback(std::bind(
          &SemanticSegmentationLayer::syncSegmConfPointcloudCb, this,
          std::placeholders::_1, std::placeholders::_2,
          std::placeholders::_3, segmentation_buffers_.back()));
        segm_conf_pc_notifiers_.push_back(segm_conf_pc_sync);
        RCLCPP_INFO(
          logger_, "Confidence is enabled for source %s (using ExactTime sync)",
          source.c_str());
      }
    }
    else
    {
      RCLCPP_WARN(logger_, "Confidence topic was empty for source %s, not using segmentation confidence in that source", source.c_str());
      if (use_approximate_time_sync_)
      {
        auto segm_pc_approx_sync = std::make_shared<ApproxSync2>(
          ApproxSyncPolicy2(sensor_data_depth_),
          *semantic_segmentation_subs_.back(), *pointcloud_tf_subs_.back());
        segm_pc_approx_sync->setMaxIntervalDuration(rclcpp::Duration(0, 100000000));
        segm_pc_approx_sync->registerCallback(std::bind(
          &SemanticSegmentationLayer::syncSegmPointcloudCb, this,
          std::placeholders::_1, std::placeholders::_2, segmentation_buffers_.back()));
        segm_pc_notifiers_.push_back(segm_pc_approx_sync);
      }
      else
      {
#if RCLCPP_VERSION_GTE(29, 6, 0)
        auto segm_pc_sync = std::make_shared<ExactSync2>(
          sensor_data_depth_,
          *semantic_segmentation_subs_.back(), *pointcloud_tf_subs_.back());
#else
        auto segm_pc_sync = std::make_shared<ExactSync2>(
          *semantic_segmentation_subs_.back(), *pointcloud_tf_subs_.back(), sensor_data_depth_);
#endif
        segm_pc_sync->registerCallback(std::bind(
          &SemanticSegmentationLayer::syncSegmPointcloudCb, this,
          std::placeholders::_1, std::placeholders::_2, segmentation_buffers_.back()));
        segm_pc_notifiers_.push_back(segm_pc_sync);
      }
    }
  }

  updateRemovedTileTracking();

  dyn_params_handler_ = node->add_on_set_parameters_callback(
    std::bind(
      &SemanticSegmentationLayer::dynamicParametersCallback,
      this,
      std::placeholders::_1));
}

// The method is called to ask the plugin: which area of costmap it needs to update.
// Inside this method window bounds are re-calculated if need_recalculation_ is true
// and updated independently on its value.
void SemanticSegmentationLayer::updateBounds(double robot_x, double robot_y, double /*robot_yaw*/,
                                             double* min_x, double* min_y, double* max_x,
                                             double* max_y)
{
  std::lock_guard<Costmap2D::mutex_t> guard(*getMutex());
  if (rolling_window_)
  {
    updateOrigin(robot_x - getSizeInMetersX() / 2, robot_y - getSizeInMetersY() / 2);
  }
  if (!enabled_)
  {
    return;
  }

  std::vector<std::pair<SegmentationTileMap::SharedPtr, SegmentationBuffer::SharedPtr>> segmentation_tile_maps;
  getSegmentationTileMaps(segmentation_tile_maps);

  // Get current time for decay calculations
  auto node = node_.lock();
  if (!node) {
    RCLCPP_ERROR(logger_, "Failed to lock node in updateBounds");
    return;
  }
  double current_time = node->now().seconds();
  
  // Check if the current time is valid
  if (current_time <= 0.0) {
    RCLCPP_WARN(logger_, "Invalid current time in updateBounds: %.3f", current_time);
    return;
  }

  // Live tiles only, as STVL: purged tiles are touched so the master drops them.
  if (clear_decayed_tiles_) {
    resetMaps();
    if (touch_whole_layer_) {
      touch(getOriginX(), getOriginY(), min_x, min_y, max_x, max_y);
      touch(getOriginX() + getSizeInMetersX(), getOriginY() + getSizeInMetersY(), min_x, min_y, max_x, max_y);
      touch_whole_layer_ = false;
    }
  }

  // Process each tile map one at a time
  for (auto& tile_map_pair : segmentation_tile_maps)
  {
    auto buffer = tile_map_pair.second;
    buffer->lock();
    
    // Purge old observations in updateBounds before computing costs to ensure the costmap accurately reflects the current state after decay, maintaining consistency between the buffer and the costmap.
    tile_map_pair.first->purgeOldObservations(current_time);
    for (const auto& removed : tile_map_pair.first->takeRemovedTiles()) {
      const TileWorldXY world = tile_map_pair.first->indexToWorld(removed.x, removed.y);
      touch(world.x, world.y, min_x, min_y, max_x, max_y);
    }
        
    for(auto& tile: *tile_map_pair.first)
    {
      // Check if the tile has valid observations after purge
      if (tile.second.empty()) {
        continue;
      }
      
      TileWorldXY tile_world_coords = tile_map_pair.first->indexToWorld(tile.first.x, tile.first.y);
      TemporalObservationQueue& obs_queue = tile.second;      
      unsigned int mx, my;
      if (!worldToMap(tile_world_coords.x, tile_world_coords.y, mx, my))
      {
        RCLCPP_DEBUG(logger_, "Computing map coords failed");
        continue;
      }
      unsigned int index = getIndex(mx, my);
      CostHeuristicParams cost_params = buffer->getCostForClassId(obs_queue.getClassId());
      if(static_cast<int>(obs_queue.size()) >= cost_params.samples_to_max_cost && 
         obs_queue.getConfidenceSum() / obs_queue.size() > cost_params.mark_confidence)
      {
        costmap_[index] = cost_params.max_cost;
      }
      else
      {
        costmap_[index] = cost_params.base_cost;
      }
      touch(tile_world_coords.x, tile_world_coords.y, min_x, min_y, max_x, max_y);
    }
    buffer->unlock();
  }

  current_ = true;
}

// The method is called when footprint was changed.
// Here it just resets need_recalculation_ variable.
void SemanticSegmentationLayer::onFootprintChanged()
{
  RCLCPP_DEBUG(rclcpp::get_logger("nav2_costmap_2d"),
               "SemanticSegmentationLayer::onFootprintChanged(): num footprint points: %lu",
               layered_costmap_->getFootprint().size());
}

// The method is called when costmap recalculation is required.
// It updates the costmap within its window bounds.
// Inside this method the costmap gradient is generated and is writing directly
// to the resulting costmap master_grid without any merging with previous layers.
void SemanticSegmentationLayer::updateCosts(nav2_costmap_2d::Costmap2D& master_grid, int min_i,
                                            int min_j, int max_i, int max_j)
{
  std::lock_guard<Costmap2D::mutex_t> guard(*getMutex());
  if (!enabled_)
  {
    return;
  }

  if (!current_ && was_reset_)
  {
    was_reset_ = false;
    current_ = true;
  }
  if (!costmap_)
  {
    return;
  }
  // RCLCPP_INFO(logger_, "Updating costmap");
  switch (combination_method_)
  {
    case 0:  // Overwrite
      updateWithOverwrite(master_grid, min_i, min_j, max_i, max_j);
      break;
    case 1:  // Maximum
      updateWithMax(master_grid, min_i, min_j, max_i, max_j);
      break;
    default:  // Nothing
      break;
  }
}

void SemanticSegmentationLayer::labelinfoCb(
    const std::shared_ptr<const vision_msgs::msg::LabelInfo>& label_info,
    const std::shared_ptr<semantic_segmentation_layer::SegmentationBuffer> & buffer)
    {
      buffer->createSegmentationCostMultimap(*label_info);
    }

void SemanticSegmentationLayer::syncSegmPointcloudCb(
  const std::shared_ptr<const sensor_msgs::msg::Image>& segmentation,
  const std::shared_ptr<const sensor_msgs::msg::PointCloud2>& pointcloud,
  const std::shared_ptr<semantic_segmentation_layer::SegmentationBuffer> & buffer)
{
  if (segmentation->width * segmentation->height != pointcloud->width * pointcloud->height)
  {
    RCLCPP_WARN(logger_,
                "Pointcloud and segmentation sizes are different, will not buffer message. "
                "segmentation->width:%u,  "
                "segmentation->height:%u, pointcloud->width:%u, pointcloud->height:%u",
                segmentation->width, segmentation->height, pointcloud->width, pointcloud->height);
    return;
  }
  unsigned expected_array_size = segmentation->width * segmentation->height;
  if (segmentation->data.size() < expected_array_size)
  {
    RCLCPP_WARN(logger_,
                "segmentation arrays have wrong sizes: data->%lu, expected->%u. "
                "Will not buffer message",
                segmentation->data.size(), expected_array_size);
    return;
  }
  if (buffer->isClassIdCostMapEmpty())
  {
    RCLCPP_WARN(logger_, "Class map is empty because a labelinfo message has not been received for topic %s. Will not buffer message", buffer->getBufferSource().c_str());
    return;
  }
  // if no confidence available, create a mask with all elements having max confidence
  // in this case the plugin thresholding will only work with the number of observations
  // accumulated in a given tile
  sensor_msgs::msg::Image conf_mask = *segmentation;
  std::fill(conf_mask.data.begin(), conf_mask.data.end(), 255);
  buffer->lock();
  buffer->bufferSegmentation(*pointcloud, *segmentation, conf_mask);
  buffer->unlock();
}

void SemanticSegmentationLayer::syncSegmConfPointcloudCb(const std::shared_ptr<const sensor_msgs::msg::Image>& segmentation,
                              const std::shared_ptr<const sensor_msgs::msg::Image>& confidence,
                              const std::shared_ptr<const sensor_msgs::msg::PointCloud2>& pointcloud,
                              const std::shared_ptr<semantic_segmentation_layer::SegmentationBuffer>& buffer)
{
  if (segmentation->width * segmentation->height != pointcloud->width * pointcloud->height)
    {
      RCLCPP_WARN(logger_,
                  "Pointcloud and segmentation sizes are different, will not buffer message. "
                  "segmentation->width:%u,  "
                  "segmentation->height:%u, pointcloud->width:%u, pointcloud->height:%u",
                  segmentation->width, segmentation->height, pointcloud->width, pointcloud->height);
      return;
    }
    unsigned expected_array_size = segmentation->width * segmentation->height;
    if (segmentation->data.size() < expected_array_size)
    {
      RCLCPP_WARN(logger_,
                  "segmentation arrays have wrong sizes: data->%lu, expected->%u. "
                  "Will not buffer message",
                  segmentation->data.size(), expected_array_size);
      return;
    }
    if (buffer->isClassIdCostMapEmpty())
    {
      RCLCPP_WARN(logger_, "Class map is empty because a labelinfo message has not been received for topic %s. Will not buffer message", buffer->getBufferSource().c_str());
      return;
    }
    buffer->lock();
    buffer->bufferSegmentation(*pointcloud, *segmentation, *confidence);
    buffer->unlock();
}

void SemanticSegmentationLayer::updateRemovedTileTracking()
{
  const bool track = enabled_ && clear_decayed_tiles_;
  // Cells painted while untracked can only leave the master grid through one full touch
  touch_whole_layer_ = track;
  for (auto& buffer : segmentation_buffers_) {
    buffer->lock();
    buffer->getSegmentationTileMap()->setTrackRemovedTiles(track);
    buffer->unlock();
  }
}

void SemanticSegmentationLayer::reset()
{
  std::lock_guard<Costmap2D::mutex_t> guard(*getMutex());
  resetMaps();
  // Live tiles repaint the costmap on every update, so a reset that keeps them lasts one cycle
  if (clear_tile_maps_on_reset_) {
    for (auto& buffer : segmentation_buffers_) {
      buffer->lock();
      buffer->getSegmentationTileMap()->clear();
      buffer->unlock();
    }
  }
  current_ = false;
  was_reset_ = true;
}

bool SemanticSegmentationLayer::getSegmentationTileMaps(
    std::vector<std::pair<SegmentationTileMap::SharedPtr, SegmentationBuffer::SharedPtr>>& segmentation_tile_maps)
{
  bool current = true;
  // get the marking observations
  for (unsigned int i = 0; i < segmentation_buffers_.size(); ++i) {
    segmentation_buffers_[i]->lock();
    SegmentationTileMap::SharedPtr tile_map = segmentation_buffers_[i]->getSegmentationTileMap();
    segmentation_tile_maps.emplace_back(std::make_pair(tile_map, segmentation_buffers_[i]));
    segmentation_buffers_[i]->unlock();
  }
  return current;
}

bool SemanticSegmentationLayer::isDynamicBoolParameter(const std::string& name) const
{
  if (name == name_ + "." + "enabled" || name == name_ + "." + "clear_tile_maps_on_reset" ||
      name == name_ + "." + "clear_decayed_tiles")
  {
    return true;
  }
  // dominant_priority is per source and per class type, so build every name it
  // could have and compare them whole.
  for (const auto& buffer : segmentation_buffers_) {
    for (const auto& class_type : buffer->getClassTypes()) {
      if (name == name_ + "." + buffer->getBufferSource() + "." + class_type + ".dominant_priority") {
        return true;
      }
    }
  }
  return false;
}

void SemanticSegmentationLayer::updateBoolParameter(const rclcpp::Parameter& parameter)
{
  const auto& name = parameter.get_name();
  if (name == name_ + "." + "enabled") {
    enabled_ = parameter.as_bool();
    updateRemovedTileTracking();
    return;
  }
  if (name == name_ + "." + "clear_tile_maps_on_reset") {
    clear_tile_maps_on_reset_ = parameter.as_bool();
    return;
  }
  if (name == name_ + "." + "clear_decayed_tiles") {
    clear_decayed_tiles_ = parameter.as_bool();
    updateRemovedTileTracking();
    return;
  }
  for (auto& buffer : segmentation_buffers_) {
    for (auto& class_type : buffer->getClassTypes()) {
      if (name != name_ + "." + buffer->getBufferSource() + "." + class_type + ".dominant_priority") {
        continue;
      }
      for (auto& class_name : buffer->getClassNamesForType(class_type)) {
        if (!buffer->hasClassName(class_name)) {
          RCLCPP_WARN(logger_,
                      "Ignoring %s: class '%s' is not known yet, the labelinfo topic has not "
                      "been received. Set it again once segmentation is running.",
                      name.c_str(), class_name.c_str());
          continue;
        }
        CostHeuristicParams cost_params = buffer->getCostForClassName(class_name);
        cost_params.dominant_priority = parameter.as_bool();
        buffer->updateClassMap(class_name, cost_params);
      }
    }
  }
}

rcl_interfaces::msg::SetParametersResult
SemanticSegmentationLayer::dynamicParametersCallback(
  std::vector<rclcpp::Parameter> parameters)
{
  std::lock_guard<Costmap2D::mutex_t> guard(*getMutex());
  auto result = rcl_interfaces::msg::SetParametersResult();
  result.successful = true;

  // Validate the whole batch before touching anything: a rejected set must leave the
  // layer exactly as it was.
  for (const auto& parameter : parameters) {
    const auto& name = parameter.get_name();
    if (parameter.get_type() == rclcpp::ParameterType::PARAMETER_BOOL && owned_params_.count(name) &&
        !isDynamicBoolParameter(name))
    {
      // Load time only. Rejecting keeps them from reading back as changed while the
      // layer still uses the startup value.
      result.successful = false;
      result.reason = name + " is not a dynamic parameter of this layer";
      return result;
    }
  }

  // Applies `update` to the cost of every class of `class_type` in `buffer`, skipping the
  // classes the labelinfo topic has not announced yet: their lookup would throw.
  auto updateClassCosts = [this](const SegmentationBuffer::SharedPtr& buffer, const std::string& class_type,
                                 const std::string& param_name,
                                 const std::function<void(CostHeuristicParams&)>& update) {
    for (auto& class_name : buffer->getClassNamesForType(class_type)) {
      if (!buffer->hasClassName(class_name)) {
        RCLCPP_WARN(logger_,
                    "Ignoring %s: class '%s' is not known yet, the labelinfo topic has not "
                    "been received. Set it again once segmentation is running.",
                    param_name.c_str(), class_name.c_str());
        continue;
      }
      CostHeuristicParams cost_params = buffer->getCostForClassName(class_name);
      update(cost_params);
      buffer->updateClassMap(class_name, cost_params);
    }
  };

  for (const auto& parameter : parameters) {
    const auto& type = parameter.get_type();
    const auto& name = parameter.get_name();

    if (type == rclcpp::ParameterType::PARAMETER_BOOL) {
      updateBoolParameter(parameter);
      continue;
    }

    for (auto& buffer : segmentation_buffers_) {
      const std::string prefix = name_ + "." + buffer->getBufferSource() + ".";
      if (name.rfind(prefix, 0) != 0) {
        continue;
      }
      const std::string field = name.substr(prefix.size());

      if (type == rclcpp::ParameterType::PARAMETER_DOUBLE) {
        const double value = parameter.as_double();
        // The buffer reads these while it holds its own lock
        buffer->lock();
        if (field == "max_obstacle_distance") {
          buffer->setMaxObstacleDistance(value);
        } else if (field == "min_obstacle_distance") {
          buffer->setMinObstacleDistance(value);
        } else if (field == "tile_map_decay_time") {
          buffer->setTileMapDecayTime(value);
        } else if (field == "fov_decay_time") {
          buffer->setFovInsideDecayTime(value);
        } else if (field == "outside_fov_decay_time") {
          buffer->setFovOutsideDecayTime(value);
        }
        buffer->unlock();
      } else if (type == rclcpp::ParameterType::PARAMETER_INTEGER) {
        const int value = static_cast<int>(parameter.as_int());
        for (auto& class_type : buffer->getClassTypes()) {
          if (field == class_type + ".base_cost") {
            updateClassCosts(buffer, class_type, name, [value](CostHeuristicParams& c) { c.base_cost = value; });
          } else if (field == class_type + ".max_cost") {
            updateClassCosts(buffer, class_type, name, [value](CostHeuristicParams& c) { c.max_cost = value; });
          } else if (field == class_type + ".mark_confidence") {
            updateClassCosts(buffer, class_type, name,
                             [value](CostHeuristicParams& c) { c.mark_confidence = value; });
          } else if (field == class_type + ".samples_to_max_cost") {
            updateClassCosts(buffer, class_type, name,
                             [value](CostHeuristicParams& c) { c.samples_to_max_cost = value; });
          }
        }
      }
    }
  }

  return result;
}

void SemanticSegmentationLayer::activate()
{
  // Subscribe to all topics
  for (unsigned int i = 0; i < semantic_segmentation_subs_.size(); ++i) {
    if (semantic_segmentation_subs_[i] != NULL) {
      semantic_segmentation_subs_[i]->subscribe();
    }
  }
  for (unsigned int i = 0; i < semantic_segmentation_confidence_subs_.size(); ++i) {
    if (semantic_segmentation_confidence_subs_[i] != NULL) {
      semantic_segmentation_confidence_subs_[i]->subscribe();
    }
  }
  for (unsigned int i = 0; i < label_info_subs_.size(); ++i) {
    if (label_info_subs_[i] != NULL) {
      label_info_subs_[i]->subscribe();
    }
  }
  for (unsigned int i = 0; i < pointcloud_subs_.size(); ++i) {
    if (pointcloud_subs_[i] != NULL) {
      pointcloud_subs_[i]->subscribe();
    }
  }
}

void SemanticSegmentationLayer::deactivate()
{
  // Unsubscribe from all topics
  for (unsigned int i = 0; i < semantic_segmentation_subs_.size(); ++i) {
    if (semantic_segmentation_subs_[i] != NULL) {
      semantic_segmentation_subs_[i]->unsubscribe();
    }
  }
  for (unsigned int i = 0; i < semantic_segmentation_confidence_subs_.size(); ++i) {
    if (semantic_segmentation_confidence_subs_[i] != NULL) {
      semantic_segmentation_confidence_subs_[i]->unsubscribe();
    }
  }
  for (unsigned int i = 0; i < label_info_subs_.size(); ++i) {
    if (label_info_subs_[i] != NULL) {
      label_info_subs_[i]->unsubscribe();
    }
  }
  for (unsigned int i = 0; i < pointcloud_subs_.size(); ++i) {
    if (pointcloud_subs_[i] != NULL) {
      pointcloud_subs_[i]->unsubscribe();
    }
  }
}

}  // namespace semantic_segmentation_layer

// This is the macro allowing a semantic_segmentation_layer::SemanticSegmentationLayer class
// to be registered in order to be dynamically loadable of base type nav2_costmap_2d::Layer.
// Usually places in the end of cpp-file where the loadable class written.
#include "pluginlib/class_list_macros.hpp"
PLUGINLIB_EXPORT_CLASS(semantic_segmentation_layer::SemanticSegmentationLayer, nav2_costmap_2d::Layer)

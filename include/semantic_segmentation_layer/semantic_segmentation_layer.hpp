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
#ifndef SEMANTIC_SEGMENTATION_LAYER_HPP_
#define SEMANTIC_SEGMENTATION_LAYER_HPP_

#include <functional>
#include <unordered_map>
#include <unordered_set>
#include <variant>

#include "rclcpp/rclcpp.hpp"
#include "rclcpp/version.h"
#include "rclcpp_lifecycle/lifecycle_node.hpp"

#include "message_filters/subscriber.hpp"
#include "message_filters/synchronizer.hpp"
#include "message_filters/sync_policies/approximate_time.hpp"
#include "message_filters/time_synchronizer.hpp"
#include "nav2_costmap_2d/costmap_layer.hpp"
#include "nav2_costmap_2d/layer.hpp"
#include "nav2_costmap_2d/layered_costmap.hpp"
#include "semantic_segmentation_layer/segmentation_buffer.hpp"
#include "nav2_ros_common/node_utils.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "tf2_ros/message_filter.hpp"
#include "vision_msgs/msg/label_info.hpp"

namespace semantic_segmentation_layer {
/**
 * @class SemanticSegmentationLayer
 * @brief Takes in semantic segmentation messages and aligned pointclouds to populate the 2D costmap
 */
class SemanticSegmentationLayer : public nav2_costmap_2d::CostmapLayer
{
   public:
    /**
     * @brief A constructor
     */
    SemanticSegmentationLayer();

    /**
     * @brief A destructor
     */
    virtual ~SemanticSegmentationLayer() {}

    /**
     * @brief Initialization process of layer on startup
     */
    virtual void onInitialize();
    /**
     * @brief Update the bounds of the master costmap by this layer's update dimensions. 
     * This method includes temporal consistency by purging old observations
     * before calculating costs, ensuring the costmap reflects the current state
     * after decay time has been applied.
     * @param robot_x X pose of robot
     * @param robot_y Y pose of robot
     * @param robot_yaw Robot orientation
     * @param min_x X min map coord of the window to update
     * @param min_y Y min map coord of the window to update
     * @param max_x X max map coord of the window to update
     * @param max_y Y max map coord of the window to update
     */
    virtual void updateBounds(double robot_x, double robot_y, double robot_yaw, double* min_x, double* min_y,
                              double* max_x, double* max_y);
    /**
     * @brief Update the costs in the master costmap in the window
     * @param master_grid The master costmap grid to update
     * @param min_x X min map coord of the window to update
     * @param min_y Y min map coord of the window to update
     * @param max_x X max map coord of the window to update
     * @param max_y Y max map coord of the window to update
     */
    virtual void updateCosts(nav2_costmap_2d::Costmap2D& master_grid, int min_i, int min_j, int max_i, int max_j);

    /**
     * @brief Reset this costmap
     */
    virtual void reset();

    virtual void onFootprintChanged();

    /**
     * @brief If clearing operations should be processed on this layer or not
     */
    virtual bool isClearable() { return true; }

    /**
     * @brief Activate this layer - subscribe to topics
     */
    virtual void activate();

    /**
     * @brief Deactivate this layer - unsubscribe from topics
     */
    virtual void deactivate();

    /**
     * @brief Get the buffers and the tile maps the plugin stores. one for each source. Takes a vector of tile maps
     * as reference and fills it inside the function
     * @param segmentation_tile_maps the vector of tile maps to be filled by the function
     * @return whether the tile maps could be retrieved and filled successfully
     */
    bool getSegmentationTileMaps(std::vector<std::pair<SegmentationTileMap::SharedPtr, SegmentationBuffer::SharedPtr>>& segmentation_tile_maps);

    rcl_interfaces::msg::SetParametersResult dynamicParametersCallback(std::vector<rclcpp::Parameter> parameters);

   private:
    /**
     * @brief Purged tiles are only tracked while the layer paints with clear_decayed_tiles, so they never pile up
     */
    void updateRemovedTileTracking();

    /**
     * @brief Whether a bool parameter of this layer can change at runtime
     *
     * enabled, clear_tile_maps_on_reset, clear_decayed_tiles and every
     * <source>.<class_type>.dominant_priority are; the rest are load time only.
     */
    bool isDynamicBoolParameter(const std::string& name) const;

    /**
     * @brief Applies a runtime change of one of the dynamic bool parameters
     */
    void updateBoolParameter(const rclcpp::Parameter& parameter);

    void syncSegmPointcloudCb(const std::shared_ptr<const sensor_msgs::msg::Image>& segmentation,
                              const std::shared_ptr<const sensor_msgs::msg::PointCloud2>& pointcloud,
                              const std::shared_ptr<semantic_segmentation_layer::SegmentationBuffer>& buffer);

    void syncSegmConfPointcloudCb(const std::shared_ptr<const sensor_msgs::msg::Image>& segmentation,
                                  const std::shared_ptr<const sensor_msgs::msg::Image>& confidence,
                                  const std::shared_ptr<const sensor_msgs::msg::PointCloud2>& pointcloud,
                                  const std::shared_ptr<semantic_segmentation_layer::SegmentationBuffer>& buffer);

    void labelinfoCb(const std::shared_ptr<const vision_msgs::msg::LabelInfo>& label_info,
                     const std::shared_ptr<semantic_segmentation_layer::SegmentationBuffer>& buffer);

    // Kilted+ (rclcpp >= 29.6) infers NodeType so the second template arg is dropped;
    // earlier distros default to rclcpp::Node and need LifecycleNode spelled out.
#if RCLCPP_VERSION_GTE(29, 6, 0)
    template <typename M>
    using SubFilter = message_filters::Subscriber<M>;
#else
    template <typename M>
    using SubFilter = message_filters::Subscriber<M, rclcpp_lifecycle::LifecycleNode>;
#endif

    std::vector<std::shared_ptr<SubFilter<sensor_msgs::msg::Image>>> semantic_segmentation_subs_;
    std::vector<std::shared_ptr<SubFilter<sensor_msgs::msg::Image>>>
        semantic_segmentation_confidence_subs_;
    std::vector<std::shared_ptr<SubFilter<vision_msgs::msg::LabelInfo>>> label_info_subs_;
    std::vector<std::shared_ptr<SubFilter<sensor_msgs::msg::PointCloud2>>> pointcloud_subs_;
    using ExactSync2 = message_filters::TimeSynchronizer<sensor_msgs::msg::Image, sensor_msgs::msg::PointCloud2>;
    using ExactSync3 = message_filters::TimeSynchronizer<sensor_msgs::msg::Image, sensor_msgs::msg::Image, sensor_msgs::msg::PointCloud2>;
    using ApproxSyncPolicy2 = message_filters::sync_policies::ApproximateTime<sensor_msgs::msg::Image, sensor_msgs::msg::PointCloud2>;
    using ApproxSyncPolicy3 = message_filters::sync_policies::ApproximateTime<sensor_msgs::msg::Image, sensor_msgs::msg::Image, sensor_msgs::msg::PointCloud2>;
    using ApproxSync2 = message_filters::Synchronizer<ApproxSyncPolicy2>;
    using ApproxSync3 = message_filters::Synchronizer<ApproxSyncPolicy3>;
    using Sync2Variant = std::variant<std::shared_ptr<ExactSync2>, std::shared_ptr<ApproxSync2>>;
    using Sync3Variant = std::variant<std::shared_ptr<ExactSync3>, std::shared_ptr<ApproxSync3>>;

    std::vector<Sync2Variant> segm_pc_notifiers_;
    std::vector<Sync3Variant> segm_conf_pc_notifiers_;
    std::vector<std::shared_ptr<tf2_ros::MessageFilter<sensor_msgs::msg::PointCloud2>>> pointcloud_tf_subs_;

    // debug publishers
    std::map<std::string, std::shared_ptr<rclcpp::Publisher<sensor_msgs::msg::PointCloud2>>> proc_pointcloud_pubs_map_;

    std::vector<std::shared_ptr<semantic_segmentation_layer::SegmentationBuffer>> segmentation_buffers_;

    rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr dyn_params_handler_;

    std::string global_frame_;
    std::string topics_string_;

    // Full names of the parameters this layer declared. The callback runs on
    // the costmap node, so it also sees every other layer's parameters.
    std::unordered_set<std::string> owned_params_;

    std::map<std::string, uint8_t> class_map_;

    bool rolling_window_;
    bool was_reset_;
    bool use_approximate_time_sync_;
    bool clear_tile_maps_on_reset_;
    bool clear_decayed_tiles_;
    bool touch_whole_layer_ = false;
    int sensor_data_depth_;
    int combination_method_;
};

}  // namespace semantic_segmentation_layer

#endif  // SEMANTIC_SEGMENTATION_LAYER_HPP_

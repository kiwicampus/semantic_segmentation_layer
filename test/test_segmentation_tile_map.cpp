// Copyright (c) 2026 Kiwibot
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <gtest/gtest.h>

#include <string>
#include <unordered_map>
#include <vector>

#include "semantic_segmentation_layer/segmentation_buffer.hpp"

namespace
{

constexpr float kResolution = 0.1f;

void observe(SegmentationTileMap& map, int x, int y, double stamp)
{
  TileObservation obs{1, 1.0f, stamp};
  TileIndex idx{x, y};
  map.pushObservation(obs, idx);
}

}  // namespace

TEST(SegmentationTileMap, ClearDropsEveryTile)
{
  SegmentationTileMap map(kResolution, 10.0f);
  observe(map, 0, 0, 1.0);
  observe(map, 3, -2, 1.0);
  ASSERT_EQ(map.size(), 2);

  map.clear();

  EXPECT_EQ(map.size(), 0);
  EXPECT_EQ(map.begin(), map.end());
}

TEST(SegmentationTileMap, PurgedTilesAreNotTrackedByDefault)
{
  SegmentationTileMap map(kResolution, 1.0f);
  observe(map, 0, 0, 0.0);

  map.purgeOldObservations(5.0);

  EXPECT_EQ(map.size(), 0);
  // Off by default so the list never piles up when nobody drains it
  EXPECT_TRUE(map.takeRemovedTiles().empty());
}

TEST(SegmentationTileMap, TrackedPurgedTilesAreReturnedOnce)
{
  SegmentationTileMap map(kResolution, 1.0f);
  map.setTrackRemovedTiles(true);
  observe(map, 2, 4, 0.0);   // decays
  observe(map, 5, 5, 4.5);   // still alive at t=5

  map.purgeOldObservations(5.0);

  const std::vector<TileIndex> removed = map.takeRemovedTiles();
  ASSERT_EQ(removed.size(), 1u);
  EXPECT_EQ(removed[0], (TileIndex{2, 4}));
  EXPECT_EQ(map.size(), 1);
  // Drained by the first call
  EXPECT_TRUE(map.takeRemovedTiles().empty());
}

TEST(SegmentationTileMap, DisablingTrackingDropsPendingTiles)
{
  SegmentationTileMap map(kResolution, 1.0f);
  map.setTrackRemovedTiles(true);
  observe(map, 0, 0, 0.0);
  map.purgeOldObservations(5.0);

  map.setTrackRemovedTiles(false);

  EXPECT_TRUE(map.takeRemovedTiles().empty());
}

TEST(SegmentationTileMap, ClearDropsPendingRemovedTiles)
{
  SegmentationTileMap map(kResolution, 1.0f);
  map.setTrackRemovedTiles(true);
  observe(map, 0, 0, 0.0);
  map.purgeOldObservations(5.0);

  map.clear();

  EXPECT_TRUE(map.takeRemovedTiles().empty());
}

TEST(SegmentationTileMap, DecayTimeChangeReachesExistingTiles)
{
  SegmentationTileMap map(kResolution, 10.0f);
  observe(map, 0, 0, 0.0);

  // Queues copy the decay time when created: without propagation this tile
  // would keep living for the old 10 s.
  map.setDecayTime(1.0f);
  map.purgeOldObservations(2.0);

  EXPECT_FLOAT_EQ(map.getDecayTime(), 1.0f);
  EXPECT_EQ(map.size(), 0);
}

TEST(SegmentationTileMap, DecayTimeChangeReachesNewTiles)
{
  SegmentationTileMap map(kResolution, 10.0f);
  map.setDecayTime(1.0f);
  observe(map, 0, 0, 0.0);

  map.purgeOldObservations(2.0);

  EXPECT_EQ(map.size(), 0);
}

TEST(SegmentationCostMultimap, HasClassNameBeforeLabelInfo)
{
  // What the layer holds until the labelinfo topic arrives
  SegmentationCostMultimap multimap;

  EXPECT_FALSE(multimap.hasClassName("sidewalk"));
}

TEST(SegmentationCostMultimap, HasClassNameAfterLabelInfo)
{
  const std::unordered_map<std::string, uint8_t> name_to_id{{"sidewalk", 1}, {"grass", 2}};
  const std::unordered_map<std::string, CostHeuristicParams> name_to_cost{
    {"sidewalk", CostHeuristicParams{0, 0, 0, 0, false}},
    {"grass", CostHeuristicParams{254, 254, 0, 0, false}}};
  SegmentationCostMultimap multimap(name_to_id, name_to_cost);

  EXPECT_TRUE(multimap.hasClassName("sidewalk"));
  EXPECT_TRUE(multimap.hasClassName("grass"));
  EXPECT_FALSE(multimap.hasClassName("water"));
}

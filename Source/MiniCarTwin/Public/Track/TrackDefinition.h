#pragma once

#include "CoreMinimal.h"

/**
 * Track layout (tracks/layouts/<id>.json) and road geometry, mirroring python/src/minicar_twin/track/.
 *
 * Track frame (ROS convention): right-handed, metres, x east, y north, z up, origin at the mat centre.
 * Headings are radians counter-clockwise from +x; lateral offsets are positive to the left of travel.
 * The Python baker writes reference samples into bake.json; an automation test checks both sides agree.
 */

/** Planar pose in the track frame. */
struct MINICARTWIN_API FTrackPose2D
{
	double X = 0.0;
	double Y = 0.0;
	double Heading = 0.0;

	/** Same heading, moved Lateral metres to the left. */
	FTrackPose2D Offset(double Lateral) const;
};

/** A line (Curvature == 0) or constant-curvature arc (+1/R turns left, -1/R right) of a road reference line. */
struct MINICARTWIN_API FTrackSegment
{
	double Station = 0.0;
	double Length = 0.0;
	double Curvature = 0.0;
	FTrackPose2D Start;

	double EndStation() const { return Station + Length; }
	FTrackPose2D PoseAt(double U) const;

	/** Closest point: distance from the segment start (clamped), signed lateral offset, squared distance. */
	void Project(double X, double Y, double& OutU, double& OutLateral, double& OutDistanceSquared) const;
};

struct FTrackProjection
{
	double Station = 0.0;
	double Lateral = 0.0;
	double Heading = 0.0;
	double Distance = 0.0;
	int32 Segment = INDEX_NONE;
};

/** Two-lane road (one lane per direction) along a G1-continuous reference line. */
struct MINICARTWIN_API FTrackRoad
{
	FString Id;
	bool bClosed = false;
	double LaneWidth = 0.4;
	double Shoulder = 0.0;
	TArray<FTrackSegment> Segments;

	double Length() const { return Segments.Num() > 0 ? Segments.Last().EndStation() : 0.0; }
	/** Half width of the paved surface. */
	double HalfWidth() const { return LaneWidth + Shoulder; }
	/** Wrap (closed road) or clamp (open road) a station to the road. */
	double WrapStation(double S) const;
	/** Shortest signed station difference To - From (wraps on closed roads). */
	double StationDelta(double From, double To) const;
	FTrackPose2D PoseAt(double S) const;
	FTrackProjection Project(double X, double Y) const;
};

struct FTrackStopLine
{
	FString Id;
	FString Road;
	double Station = 0.0;
	double Width = 0.0;
	FString Lanes;
};

struct FTrackCrosswalk
{
	FString Id;
	FString Road;
	double Station = 0.0;
	double Length = 0.0;
	double StripeWidth = 0.0;
	double StripeGap = 0.0;
};

/** Pose given along a road: station, lateral offset (left +) and yaw relative to the road heading. */
struct FTrackPlacement
{
	FString Road;
	double Station = 0.0;
	double Lateral = 0.0;
	double YawDeg = 0.0;
};

struct FTrackProp
{
	FString Id;
	FString Type;
	FString StopLine;
	FTrackPlacement Placement;
};

struct MINICARTWIN_API FTrackDefinition
{
	FString Id;
	FString Description;
	FString SourcePath;
	/** Lower-case SHA-1 of the layout file bytes; bake.json records the hash it was baked from. */
	FString SourceSha1;
	FVector2D MatSize = FVector2D(8.0, 6.0);
	int32 PxPerM = 512;
	double WallHeight = 0.25;
	double WallThickness = 0.04;
	TArray<FTrackRoad> Roads;
	TArray<FTrackStopLine> StopLines;
	TArray<FTrackCrosswalk> Crosswalks;
	TArray<FTrackProp> Props;
	FTrackPlacement Spawn;

	const FTrackRoad* FindRoad(const FString& RoadId) const;

	/** Road pose at the station, moved Lateral to the left and turned by YawDeg. */
	bool Resolve(const FTrackPlacement& Placement, FTrackPose2D& OutPose) const;

	bool IsInsideMat(double X, double Y, double Margin = 0.0) const;

	static bool LoadFromFile(const FString& FilePath, FTrackDefinition& Out, FString& OutError);
	static bool LoadFromString(const FString& Json, const FString& SourceName, FTrackDefinition& Out, FString& OutError);
};

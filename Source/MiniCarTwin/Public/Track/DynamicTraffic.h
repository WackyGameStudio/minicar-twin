#pragma once

#include "CoreMinimal.h"
#include "Track/TrackDefinition.h"
#include "TwinBicycleModel.h"
#include "TwinScan2D.h"

enum class EDynamicNpcKind : uint8
{
	LeadVehicle,
	Pedestrian,
	CutInVehicle,
};

struct MINICARTWIN_API FDynamicNpcActor
{
	FString Id;
	EDynamicNpcKind Kind = EDynamicNpcKind::LeadVehicle;
	double StationM = 0.0;
	double LateralM = -0.20;
	double SpeedMps = 0.0;
	double TargetSpeedMps = 0.0;
	double LengthM = 0.42;
	double WidthM = 0.18;
	double HeightM = 0.11;
	double TriggerDistM = 2.2;
	double BrakeDecelMps2 = 2.5;
	double LateralStartM = -0.55;
	double LateralEndM = 0.45;
	double CrossSpeedMps = 0.55;
	double MergeDurationS = 1.6;
	bool bTriggered = false;
	double TriggerTimeS = 0.0;

	// World-track planar pose updated every substep
	double X = 0.0;
	double Y = 0.0;
	double Heading = 0.0;
};

/**
 * Deterministic 200 Hz manager for dynamic traffic actors (lead vehicle, crosswalk pedestrian, cut-in vehicle).
 * Configured via LockstepResetRequest.scenario_json ("npcs" array).
 */
class MINICARTWIN_API FDynamicTrafficManager
{
public:
	void Reset(const FTrackDefinition& Track, const FString& ScenarioJson);
	void Step(const FTrackDefinition& Track, const FTwinVehicleState& EgoState, double SimTime, double Dt);

	const TArray<FDynamicNpcActor>& GetActors() const { return Actors; }
	void GetScanObstacles(TArray<FTwinScanObstacle>& OutObstacles) const;
	void GetColliderData(TArray<FTrackPose2D>& OutPoses, TArray<FVector2D>& OutHalfSizes, TArray<double>& OutSpeeds) const;

private:
	void UpdateActorPose(const FTrackDefinition& Track, FDynamicNpcActor& Actor) const;

	TArray<FDynamicNpcActor> Actors;
};

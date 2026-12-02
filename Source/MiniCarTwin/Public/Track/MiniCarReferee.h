#pragma once

#include "CoreMinimal.h"
#include "Track/TrackDefinition.h"
#include "TwinBicycleModel.h"
#include "Vehicle/MiniCarVehicleConfig.h"

struct MINICARTWIN_API FMiniCarStopRuleState
{
	FString StopLineId;
	FString PropType;
	FString Lanes;
	double StationM = 0.0;
	double DwellSec = 0.0;
	bool bCleared = false;
};

/**
 * Automated episode referee for MiniCarTwin.
 * Evaluates road progress, lap count, off-track departures, red-light crossings,
 * mandatory stop-sign dwells, and hazard collisions deterministically per physics substep.
 */
class MINICARTWIN_API FMiniCarReferee
{
public:
	void Reset(const FTrackDefinition& Track, const FTwinVehicleState& State);
	void Step(
		const FTrackDefinition& Track,
		const FTwinVehicleState& State,
		const FMiniCarBody& Body,
		const FString& TrafficLightState,
		const TArray<FTrackPose2D>& HazardPoses,
		double Dt);

	double SimTime = 0.0;
	double StationM = 0.0;
	double LateralOffsetM = 0.0;
	double ProgressM = 0.0;
	int32 LapCount = 0;
	bool bOffTrack = false;
	bool bRedLightViolation = false;
	bool bStopSignViolation = false;
	bool bCollision = false;
	bool bFinished = false;

private:
	double LastStationM = 0.0;
	TArray<FMiniCarStopRuleState> StopRules;
};

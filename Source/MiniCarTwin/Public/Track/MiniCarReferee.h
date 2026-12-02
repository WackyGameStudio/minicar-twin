#pragma once

#include "CoreMinimal.h"
#include "Track/DynamicTraffic.h"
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
 * mandatory stop-sign dwells, hazard/NPC collisions, CARLA Driving Score, TTC, and nuPlan comfort metrics.
 */
class MINICARTWIN_API FMiniCarReferee
{
public:
	void Reset(const FTrackDefinition& Track, const FTwinVehicleState& State, double InTargetDistanceM = 0.0);

	void Step(
		const FTrackDefinition& Track,
		const FTwinVehicleState& State,
		const FMiniCarBody& Body,
		const FString& TrafficLightState,
		const TArray<FTrackPose2D>& HazardPoses,
		double Dt);

	void StepWithTraffic(
		const FTrackDefinition& Track,
		const FTwinVehicleState& State,
		const FMiniCarBody& Body,
		const FString& TrafficLightState,
		const TArray<FTrackPose2D>& HazardPoses,
		const TArray<FTrackPose2D>& NpcPoses,
		const TArray<FVector2D>& NpcHalfSizes,
		const TArray<double>& NpcSpeeds,
		double Dt);

	FString BuildMetricsJson(
		const FTwinVehicleState& State,
		const TArray<FDynamicNpcActor>& Npcs,
		double ImuNoiseStd = 0.0,
		int32 Seed = 0,
		int32 StepIndex = 0) const;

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

	// V&V v2 metrics
	double TargetDistanceM = 18.283;
	double RouteCompletion = 0.0;
	double InfractionPenalty = 1.0;
	double DrivingScore = 0.0;
	double MinClearanceM = 99.0;
	double MinTtcS = 99.0;
	double AccelLongMps2 = 0.0;
	double AccelLatMps2 = 0.0;
	double JerkMps3 = 0.0;
	double SteerRateRadS = 0.0;
	double YawRateRadS = 0.0;
	double MaxAbsAccelLong = 0.0;
	double MaxAbsAccelLat = 0.0;
	double MaxAbsJerk = 0.0;
	double MaxAbsSteerRate = 0.0;

	double RmsJerkMps3() const { return ComfortSamples > 0 ? FMath::Sqrt(SumSqJerk / ComfortSamples) : 0.0; }
	double RmsLatAccelMps2() const { return ComfortSamples > 0 ? FMath::Sqrt(SumSqLatAccel / ComfortSamples) : 0.0; }

private:
	double LastStationM = 0.0;
	TArray<FMiniCarStopRuleState> StopRules;

	bool bPrevHadState = false;
	double PrevSpeed = 0.0;
	double PrevYaw = 0.0;
	double PrevSteerAngle = 0.0;
	double PrevAccelLong = 0.0;
	double SumSqJerk = 0.0;
	double SumSqLatAccel = 0.0;
	int64 ComfortSamples = 0;

	bool bPenalizedCollision = false;
	bool bPenalizedOffTrack = false;
	bool bPenalizedRedLight = false;
	bool bPenalizedStopSign = false;
};

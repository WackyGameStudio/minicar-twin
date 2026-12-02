#pragma once

#include "CoreMinimal.h"
#include "Track/TrackAutopilot.h"
#include "TwinBicycleModel.h"
#include "TwinCameraModel.h"
#include "TwinScan2D.h"

/** Proxy body dimensions (m), relative to base_link (rear-axle centre on the ground). */
struct FMiniCarBody
{
	double Length = 0.44;
	double Width = 0.20;
	double Height = 0.10;
	double RearOverhang = 0.08;
	double GroundClearance = 0.03;
	double WheelRadius = 0.035;
	double WheelWidth = 0.03;
	double TrackWidth = 0.17;

	/** Distance from base_link to the front bumper. */
	double Front() const { return Length - RearOverhang; }
};

/** Vehicle config file (vehicles/<id>.json): body, dynamics, cameras, manual and autopilot settings. */
struct MINICARTWIN_API FMiniCarVehicleConfig
{
	FString Id;
	FString SourcePath;
	FMiniCarBody Body;
	FTwinBicycleParams Dynamics;
	TArray<FTwinCameraModel> Cameras;
	FTwinScan2DParams Lidar;
	bool bHasLidar = false;
	double ManualForwardSpeed = 1.0;
	double ManualReverseSpeed = 0.4;
	FTrackAutopilotParams Autopilot;

	const FTwinCameraModel* FindCamera(const FString& Name) const;

	static bool LoadFromFile(const FString& FilePath, FMiniCarVehicleConfig& Out, FString& OutError);
	static bool LoadFromString(const FString& Json, const FString& SourceName, FMiniCarVehicleConfig& Out, FString& OutError);
};

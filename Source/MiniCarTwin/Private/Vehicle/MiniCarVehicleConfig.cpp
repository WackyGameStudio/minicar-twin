#include "Vehicle/MiniCarVehicleConfig.h"

#include "Misc/FileHelper.h"
#include "TwinJson.h"

const FTwinCameraModel* FMiniCarVehicleConfig::FindCamera(const FString& Name) const
{
	return Cameras.FindByPredicate([&Name](const FTwinCameraModel& Camera) { return Camera.Name == Name; });
}

bool FMiniCarVehicleConfig::LoadFromFile(const FString& FilePath, FMiniCarVehicleConfig& Out, FString& OutError)
{
	FString Text;
	if (!FFileHelper::LoadFileToString(Text, *FilePath))
	{
		OutError = FString::Printf(TEXT("cannot read vehicle config '%s'"), *FilePath);
		return false;
	}
	if (!LoadFromString(Text, TwinPaths::ProjectRelative(FilePath), Out, OutError))
	{
		return false;
	}
	Out.SourcePath = FilePath;
	return true;
}

bool FMiniCarVehicleConfig::LoadFromString(const FString& Json, const FString& SourceName, FMiniCarVehicleConfig& Out, FString& OutError)
{
	FTwinJsonReader R(SourceName);
	const TSharedPtr<FJsonObject> Root = R.ParseString(Json);
	if (!Root.IsValid())
	{
		OutError = R.ErrorSummary();
		return false;
	}
	R.Header(Root, TEXT("minicar-vehicle"), 1);

	FMiniCarVehicleConfig Config;
	Config.Id = R.String(Root, TEXT("id"), TEXT("$"));

	const TSharedPtr<FJsonObject> Body = R.Object(Root, TEXT("body"), TEXT("$"));
	const FString BodyWhere = TEXT("$.body");
	Config.Body.Length = R.Positive(Body, TEXT("length"), BodyWhere);
	Config.Body.Width = R.Positive(Body, TEXT("width"), BodyWhere);
	Config.Body.Height = R.Positive(Body, TEXT("height"), BodyWhere);
	Config.Body.RearOverhang = R.Number(Body, TEXT("rear_overhang"), BodyWhere);
	Config.Body.GroundClearance = R.Number(Body, TEXT("ground_clearance"), BodyWhere, Config.Body.GroundClearance);
	Config.Body.WheelRadius = R.Positive(Body, TEXT("wheel_radius"), BodyWhere);
	Config.Body.WheelWidth = R.Positive(Body, TEXT("wheel_width"), BodyWhere);
	Config.Body.TrackWidth = R.Positive(Body, TEXT("track_width"), BodyWhere);

	Config.Dynamics.ReadJson(R, R.Object(Root, TEXT("dynamics"), TEXT("$")), TEXT("$.dynamics"));
	if (Config.Body.RearOverhang < 0.0 || Config.Body.RearOverhang + Config.Dynamics.Wheelbase > Config.Body.Length)
	{
		R.Error(BodyWhere, TEXT("rear_overhang + wheelbase must fit inside the body length"));
	}

	const TArray<TSharedPtr<FJsonValue>> CameraValues = R.Array(Root, TEXT("cameras"), TEXT("$"));
	for (int32 Index = 0; Index < CameraValues.Num(); ++Index)
	{
		const FString Where = FString::Printf(TEXT("$.cameras[%d]"), Index);
		FTwinCameraModel Camera;
		Camera.ReadJson(R, R.AsObject(CameraValues[Index], Where), Where);
		if (Config.FindCamera(Camera.Name))
		{
			R.Error(TEXT("$.cameras"), FString::Printf(TEXT("duplicate camera '%s'"), *Camera.Name));
		}
		Config.Cameras.Add(Camera);
	}

	if (const TSharedPtr<FJsonObject> Lidar = R.Object(Root, TEXT("lidar"), TEXT("$"), false))
	{
		Config.Lidar.ReadJson(R, Lidar, TEXT("$.lidar"));
		Config.bHasLidar = true;
	}

	if (const TSharedPtr<FJsonObject> Manual = R.Object(Root, TEXT("manual"), TEXT("$"), false))
	{
		Config.ManualForwardSpeed = R.Positive(Manual, TEXT("forward_speed"), TEXT("$.manual"), Config.ManualForwardSpeed);
		Config.ManualReverseSpeed = R.Positive(Manual, TEXT("reverse_speed"), TEXT("$.manual"), Config.ManualReverseSpeed);
	}
	if (const TSharedPtr<FJsonObject> Autopilot = R.Object(Root, TEXT("autopilot"), TEXT("$"), false))
	{
		const FString Where = TEXT("$.autopilot");
		Config.Autopilot.LateralOffset = R.Number(Autopilot, TEXT("lateral_offset"), Where, Config.Autopilot.LateralOffset);
		Config.Autopilot.LookaheadMin = R.Positive(Autopilot, TEXT("lookahead_min"), Where, Config.Autopilot.LookaheadMin);
		Config.Autopilot.LookaheadGain = R.Number(Autopilot, TEXT("lookahead_gain"), Where, Config.Autopilot.LookaheadGain);
		Config.Autopilot.CruiseSpeed = R.Positive(Autopilot, TEXT("cruise_speed"), Where, Config.Autopilot.CruiseSpeed);
	}

	if (R.HasErrors())
	{
		OutError = R.ErrorSummary();
		return false;
	}
	Out = MoveTemp(Config);
	return true;
}

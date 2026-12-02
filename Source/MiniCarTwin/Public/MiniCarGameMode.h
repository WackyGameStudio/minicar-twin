#pragma once

#include "CoreMinimal.h"
#include "GameFramework/GameModeBase.h"
#include "Track/DynamicTraffic.h"
#include "Track/MiniCarReferee.h"
#include "Vehicle/MiniCarPawn.h"
#include "MiniCarGameMode.generated.h"

class ATrackBuilder;

/**
 * Spawns the mini car at the track's spawn pose.
 *
 * Unattended screenshots for checks and docs:
 *   -MiniCarShots=front,chase,top     views to capture, in order (then the game exits)
 *   -MiniCarShotDir=<dir>             output folder (default Saved/Screenshots/MiniCar)
 *   -MiniCarShotDelay=<seconds>       game time before the first capture (default 2; combine with -MiniCarAutopilot to drive first)
 */
UCLASS()
class MINICARTWIN_API AMiniCarGameMode : public AGameModeBase
{
	GENERATED_BODY()

public:
	AMiniCarGameMode();

	virtual AActor* ChoosePlayerStart_Implementation(AController* Player) override;
	virtual APawn* SpawnDefaultPawnFor_Implementation(AController* NewPlayer, AActor* StartSpot) override;
	virtual void StartPlay() override;
	virtual void Tick(float DeltaSeconds) override;
	virtual void EndPlay(const EEndPlayReason::Type EndPlayReason) override;

private:
	ATrackBuilder* FindTrack() const;
	AMiniCarPawn* FindCar() const;
	void ProcessLockstepRequests();
	void HandleScreenshot(int32 Width, int32 Height, const TArray<FColor>& Colors);

	FMiniCarReferee Referee;
	FDynamicTrafficManager Traffic;
	bool bTrafficCycleMode = false;
	double TrafficCycleSwitchSec = 5.0;
	double LidarNoiseStdM = 0.0;
	double LidarDropoutProb = 0.0;
	double ImuNoiseStd = 0.0;
	int32 EpisodeSeed = 0;
	int32 StepCounter = 0;

	TArray<EMiniCarView> ShotViews;
	FString ShotDir;
	double ShotDelay = 2.0;
	int32 ShotIndex = 0;
	int32 FramesInView = 0;
	bool bShotPending = false;
	FDelegateHandle ScreenshotHandle;
};

#include "MiniCarGameMode.h"

#include "Engine/GameViewportClient.h"
#include "EngineUtils.h"
#include "HAL/PlatformMisc.h"
#include "ImageCore.h"
#include "ImageUtils.h"
#include "MiniCarHUD.h"
#include "MiniCarTwin.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "ShaderCompiler.h"
#include "Track/TrackBuilder.h"
#include "UnrealClient.h"

namespace
{
	/** Frames to render after switching views before capturing (camera lag, temporal AA history). */
	constexpr int32 SettleFrames = 30;

	const TCHAR* ViewFileName(EMiniCarView View)
	{
		switch (View)
		{
		case EMiniCarView::Front: return TEXT("front");
		case EMiniCarView::Top: return TEXT("top");
		default: return TEXT("chase");
		}
	}
}

AMiniCarGameMode::AMiniCarGameMode()
{
	DefaultPawnClass = AMiniCarPawn::StaticClass();
	HUDClass = AMiniCarHUD::StaticClass();
	PrimaryActorTick.bCanEverTick = true;
	PrimaryActorTick.bStartWithTickEnabled = true;
}

ATrackBuilder* AMiniCarGameMode::FindTrack() const
{
	for (TActorIterator<ATrackBuilder> It(GetWorld()); It; ++It)
	{
		return *It;
	}
	return nullptr;
}

AActor* AMiniCarGameMode::ChoosePlayerStart_Implementation(AController* Player)
{
	if (ATrackBuilder* Track = FindTrack())
	{
		return Track;
	}
	return Super::ChoosePlayerStart_Implementation(Player);
}

APawn* AMiniCarGameMode::SpawnDefaultPawnFor_Implementation(AController* NewPlayer, AActor* StartSpot)
{
	if (ATrackBuilder* Track = FindTrack(); Track && Track->EnsureLoaded())
	{
		return SpawnDefaultPawnAtTransform(NewPlayer, Track->GetSpawnTransform());
	}
	return Super::SpawnDefaultPawnFor_Implementation(NewPlayer, StartSpot);
}

void AMiniCarGameMode::StartPlay()
{
	Super::StartPlay();

	FString Shots;
	if (!FParse::Value(FCommandLine::Get(), TEXT("MiniCarShots="), Shots, false))
	{
		return;
	}
	TArray<FString> Names;
	Shots.ParseIntoArray(Names, TEXT(","));
	for (const FString& Name : Names)
	{
		ShotViews.Add(Name == TEXT("front") ? EMiniCarView::Front : (Name == TEXT("top") ? EMiniCarView::Top : EMiniCarView::Chase));
	}
	ShotDir = FPaths::Combine(FPaths::ProjectSavedDir(), TEXT("Screenshots"), TEXT("MiniCar"));
	FParse::Value(FCommandLine::Get(), TEXT("MiniCarShotDir="), ShotDir);
	FParse::Value(FCommandLine::Get(), TEXT("MiniCarShotDelay="), ShotDelay);
	ShotDir = FPaths::ConvertRelativePathToFull(ShotDir);
	ScreenshotHandle = UGameViewportClient::OnScreenshotCaptured().AddUObject(this, &AMiniCarGameMode::HandleScreenshot);
	UE_LOG(LogMiniCarTwin, Log, TEXT("Capturing %d view(s) to %s after %.1f s"), ShotViews.Num(), *ShotDir, ShotDelay);
}

void AMiniCarGameMode::EndPlay(const EEndPlayReason::Type EndPlayReason)
{
	UGameViewportClient::OnScreenshotCaptured().Remove(ScreenshotHandle);
	Super::EndPlay(EndPlayReason);
}

void AMiniCarGameMode::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);
	if (ShotViews.Num() == 0 || bShotPending)
	{
		return;
	}
	if (GetWorld()->GetTimeSeconds() < ShotDelay || (GShaderCompilingManager && GShaderCompilingManager->IsCompiling()))
	{
		return;
	}
	if (ShotIndex >= ShotViews.Num())
	{
		UE_LOG(LogMiniCarTwin, Log, TEXT("Screenshots done, exiting"));
		ShotViews.Reset();
		FPlatformMisc::RequestExit(false, TEXT("MiniCarShots"));
		return;
	}

	AMiniCarPawn* Car = nullptr;
	if (APlayerController* PlayerController = GetWorld()->GetFirstPlayerController())
	{
		Car = Cast<AMiniCarPawn>(PlayerController->GetPawn());
	}
	if (!Car)
	{
		return;
	}
	if (FramesInView == 0)
	{
		Car->SetView(ShotViews[ShotIndex]);
	}
	if (++FramesInView < SettleFrames)
	{
		return;
	}
	bShotPending = true;
	FScreenshotRequest::RequestScreenshot(false);
}

void AMiniCarGameMode::HandleScreenshot(int32 Width, int32 Height, const TArray<FColor>& Colors)
{
	if (!bShotPending || !ShotViews.IsValidIndex(ShotIndex))
	{
		return;
	}
	TArray<FColor> Opaque = Colors;
	for (FColor& Color : Opaque)
	{
		Color.A = 255;
	}
	const FString Path = FPaths::Combine(ShotDir, FString::Printf(TEXT("%s.png"), ViewFileName(ShotViews[ShotIndex])));
	const bool bSaved = FImageUtils::SaveImageByExtension(*Path, FImageView(Opaque.GetData(), Width, Height));
	UE_LOG(LogMiniCarTwin, Log, TEXT("Screenshot %s (%dx%d): %s"), *Path, Width, Height, bSaved ? TEXT("saved") : TEXT("FAILED"));
	++ShotIndex;
	FramesInView = 0;
	bShotPending = false;
}

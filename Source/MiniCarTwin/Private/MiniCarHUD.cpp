#include "MiniCarHUD.h"

#include "Engine/Canvas.h"
#include "Engine/Engine.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "Track/TrackBuilder.h"
#include "TwinVehicleMovementComponent.h"
#include "Vehicle/MiniCarPawn.h"

void AMiniCarHUD::BeginPlay()
{
	Super::BeginPlay();
	if (FParse::Param(FCommandLine::Get(), TEXT("MiniCarNoHUD")))
	{
		bShowOverlay = false;
	}
}

void AMiniCarHUD::DrawHUD()
{
	Super::DrawHUD();
	const AMiniCarPawn* Car = Cast<AMiniCarPawn>(GetOwningPawn());
	if (!bShowOverlay || !Canvas || !Car || !Car->GetMovement())
	{
		return;
	}

	const TCHAR* View = Car->GetView() == EMiniCarView::Front ? TEXT("front camera") : (Car->GetView() == EMiniCarView::Top ? TEXT("top") : TEXT("chase"));
	const TCHAR* Control = Car->Control == EMiniCarControl::Autopilot ? TEXT("autopilot (ground truth)") : (Car->Control == EMiniCarControl::External ? TEXT("external") : TEXT("manual"));
	const FTwinVehicleState State = Car->GetMovement()->GetState();

	TArray<FString> Lines;
	Lines.Add(FString::Printf(TEXT("view %s [C]   control %s [P]   reset [R]   drive W/A/S/D"), View, Control));
	Lines.Add(FString::Printf(TEXT("speed %.2f m/s   steer %+.1f deg   x %+.2f  y %+.2f m   yaw %+.1f deg"),
		State.Speed, FMath::RadiansToDegrees(State.SteerAngle), State.X, State.Y, FMath::RadiansToDegrees(State.Yaw)));
	FTrackProjection Projection;
	if (Car->GetRoadProjection(Projection))
	{
		Lines.Add(FString::Printf(TEXT("road s %.2f m   lateral %+.3f m   driven %.1f m   blocked %d"),
			Projection.Station, Projection.Lateral, Car->GetProgress(), Car->GetMovement()->GetBlockedCount()));
	}
	if (const ATrackBuilder* Track = Car->GetTrack())
	{
		Lines.Add(FString::Printf(TEXT("track %s / %s   %s"), *Track->GetTrack().Id, *Track->GetStyle(), *Track->GetStatus()));
	}

	UFont* Font = GEngine->GetSmallFont();
	const float LineHeight = 16.0f;
	float Width = 0.0f;
	for (const FString& Line : Lines)
	{
		float LineWidth = 0.0f, Ignored = 0.0f;
		GetTextSize(Line, LineWidth, Ignored, Font);
		Width = FMath::Max(Width, LineWidth);
	}
	const float X = 14.0f;
	float Y = 12.0f;
	DrawRect(FLinearColor(0.0f, 0.0f, 0.0f, 0.5f), X - 8.0f, Y - 5.0f, Width + 16.0f, Lines.Num() * LineHeight + 10.0f);
	for (const FString& Line : Lines)
	{
		DrawText(Line, FLinearColor::White, X, Y, Font);
		Y += LineHeight;
	}
}

#pragma once

#include "CoreMinimal.h"
#include "GameFramework/HUD.h"
#include "MiniCarHUD.generated.h"

/** Debug overlay: control mode, vehicle state, road coordinates and track status. Hidden with -MiniCarNoHUD. */
UCLASS()
class MINICARTWIN_API AMiniCarHUD : public AHUD
{
	GENERATED_BODY()

public:
	virtual void BeginPlay() override;
	virtual void DrawHUD() override;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "MiniCar")
	bool bShowOverlay = true;
};

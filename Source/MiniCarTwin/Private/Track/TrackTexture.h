#pragma once

#include "CoreMinimal.h"

class UTexture2D;

namespace MiniCarTrackTexture
{
	/**
	 * Load an 8-bit PNG baked by the Python track tools into a transient texture.
	 * Colour textures (bSRGB) get a gamma-correct box-filtered mip chain; data textures (labels) keep one level
	 * and nearest sampling so ids are never blended.
	 */
	UTexture2D* LoadPng(const FString& FilePath, bool bSRGB, FString& OutError);
}

#include "Track/TrackTexture.h"

#include "Engine/Texture2D.h"
#include "ImageCore.h"
#include "ImageUtils.h"
#include "TextureResource.h"
#include "UObject/Package.h"

namespace MiniCarTrackTexture
{
	UTexture2D* LoadPng(const FString& FilePath, bool bSRGB, FString& OutError)
	{
		FImage Image;
		if (!FImageUtils::LoadImage(*FilePath, Image))
		{
			OutError = FString::Printf(TEXT("cannot load image '%s'"), *FilePath);
			return nullptr;
		}

		const ERawImageFormat::Type Format = bSRGB ? ERawImageFormat::BGRA8 : ERawImageFormat::G8;
		const EGammaSpace Gamma = bSRGB ? EGammaSpace::sRGB : EGammaSpace::Linear;
		if (!bSRGB && Image.Format != ERawImageFormat::G8)
		{
			OutError = FString::Printf(TEXT("'%s' must be an 8-bit grayscale PNG (label ids)"), *FilePath);
			return nullptr;
		}
		Image.ChangeFormat(Format, Gamma);

		TArray<FImage> Levels;
		Levels.Add(MoveTemp(Image));
		while (bSRGB && (Levels.Last().SizeX > 1 || Levels.Last().SizeY > 1))
		{
			const FImage& Previous = Levels.Last();
			FImage Next;
			FImageCore::ResizeImageAllocDest(Previous, Next, FMath::Max(1, Previous.SizeX / 2), FMath::Max(1, Previous.SizeY / 2),
				Format, Gamma, FImageCore::EResizeImageFilter::Box);
			Levels.Add(MoveTemp(Next));
		}

		FTexturePlatformData* PlatformData = new FTexturePlatformData();
		PlatformData->SizeX = Levels[0].SizeX;
		PlatformData->SizeY = Levels[0].SizeY;
		PlatformData->PixelFormat = bSRGB ? PF_B8G8R8A8 : PF_G8;
		for (const FImage& Level : Levels)
		{
			FTexture2DMipMap* Mip = new FTexture2DMipMap(Level.SizeX, Level.SizeY, 1);
			PlatformData->Mips.Add(Mip);
			Mip->BulkData.Lock(LOCK_READ_WRITE);
			void* Destination = Mip->BulkData.Realloc(Level.RawData.Num());
			FMemory::Memcpy(Destination, Level.RawData.GetData(), Level.RawData.Num());
			Mip->BulkData.Unlock();
		}

		UTexture2D* Texture = NewObject<UTexture2D>(GetTransientPackage(), MakeUniqueObjectName(GetTransientPackage(), UTexture2D::StaticClass(), FName(FPaths::GetBaseFilename(FilePath))), RF_Transient);
		Texture->SetPlatformData(PlatformData);
		Texture->SRGB = bSRGB;
		Texture->NeverStream = true;
		Texture->AddressX = TA_Clamp;
		Texture->AddressY = TA_Clamp;
		Texture->Filter = bSRGB ? TF_Default : TF_Nearest;
		Texture->LODGroup = bSRGB ? TEXTUREGROUP_World : TEXTUREGROUP_Pixels2D;
		Texture->UpdateResource();
		return Texture;
	}
}

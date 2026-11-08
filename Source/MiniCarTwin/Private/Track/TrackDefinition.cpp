#include "Track/TrackDefinition.h"

#include "Misc/FileHelper.h"
#include "Misc/SecureHash.h"
#include "TwinFrames.h"
#include "TwinJson.h"

namespace
{
	constexpr double TwoPi = 2.0 * UE_DOUBLE_PI;
	constexpr double ClosureTolerance = 1e-6;

	double PositiveMod(double Value, double Modulus)
	{
		return Value - Modulus * FMath::Floor(Value / Modulus);
	}
}

FTrackPose2D FTrackPose2D::Offset(double Lateral) const
{
	return {X - Lateral * FMath::Sin(Heading), Y + Lateral * FMath::Cos(Heading), Heading};
}

FTrackPose2D FTrackSegment::PoseAt(double U) const
{
	const double H0 = Start.Heading;
	if (Curvature == 0.0)
	{
		return {Start.X + U * FMath::Cos(H0), Start.Y + U * FMath::Sin(H0), H0};
	}
	const double H = H0 + Curvature * U;
	return {Start.X + (FMath::Sin(H) - FMath::Sin(H0)) / Curvature, Start.Y - (FMath::Cos(H) - FMath::Cos(H0)) / Curvature, H};
}

void FTrackSegment::Project(double X, double Y, double& OutU, double& OutLateral, double& OutDistanceSquared) const
{
	const double H0 = Start.Heading;
	if (Curvature == 0.0)
	{
		const double C = FMath::Cos(H0), S = FMath::Sin(H0);
		const double Dx = X - Start.X, Dy = Y - Start.Y;
		const double Along = Dx * C + Dy * S;
		OutLateral = Dy * C - Dx * S;
		OutU = FMath::Clamp(Along, 0.0, Length);
		const double Excess = Along - OutU;
		OutDistanceSquared = Excess * Excess + OutLateral * OutLateral;
		return;
	}

	const double Radius = 1.0 / FMath::Abs(Curvature);
	const double Sign = Curvature > 0.0 ? 1.0 : -1.0;
	const double Cx = Start.X - FMath::Sin(H0) / Curvature;
	const double Cy = Start.Y + FMath::Cos(H0) / Curvature;
	const double Vx = X - Cx, Vy = Y - Cy;
	const double R = FMath::Sqrt(Vx * Vx + Vy * Vy);
	const double A0 = FMath::Atan2(Start.Y - Cy, Start.X - Cx);
	const double Sweep = Length / Radius;
	// angle travelled from the start radius in the direction of travel, centred on the arc middle
	const double Delta = PositiveMod(Sign * (FMath::Atan2(Vy, Vx) - A0) - 0.5 * Sweep + UE_DOUBLE_PI, TwoPi) - UE_DOUBLE_PI + 0.5 * Sweep;
	const double Clamped = FMath::Clamp(Delta, 0.0, Sweep);
	OutU = Clamped * Radius;
	OutLateral = Sign * (Radius - R);
	const double Angle = A0 + Sign * Clamped;
	const double Qx = Cx + Radius * FMath::Cos(Angle), Qy = Cy + Radius * FMath::Sin(Angle);
	OutDistanceSquared = FMath::Square(X - Qx) + FMath::Square(Y - Qy);
}

double FTrackRoad::WrapStation(double S) const
{
	const double L = Length();
	if (L <= 0.0)
	{
		return 0.0;
	}
	return bClosed ? PositiveMod(S, L) : FMath::Clamp(S, 0.0, L);
}

double FTrackRoad::StationDelta(double From, double To) const
{
	const double L = Length();
	if (!bClosed || L <= 0.0)
	{
		return To - From;
	}
	return PositiveMod(To - From + 0.5 * L, L) - 0.5 * L;
}

FTrackPose2D FTrackRoad::PoseAt(double S) const
{
	if (Segments.Num() == 0)
	{
		return {};
	}
	const double Wrapped = WrapStation(S);
	for (const FTrackSegment& Segment : Segments)
	{
		if (Wrapped <= Segment.EndStation())
		{
			return Segment.PoseAt(Wrapped - Segment.Station);
		}
	}
	const FTrackSegment& Last = Segments.Last();
	return Last.PoseAt(Last.Length);
}

FTrackProjection FTrackRoad::Project(double X, double Y) const
{
	FTrackProjection Best;
	double BestDistanceSquared = TNumericLimits<double>::Max();
	for (int32 Index = 0; Index < Segments.Num(); ++Index)
	{
		const FTrackSegment& Segment = Segments[Index];
		double U = 0.0, Lateral = 0.0, DistanceSquared = 0.0;
		Segment.Project(X, Y, U, Lateral, DistanceSquared);
		if (DistanceSquared < BestDistanceSquared)
		{
			BestDistanceSquared = DistanceSquared;
			Best.Station = Segment.Station + U;
			Best.Lateral = Lateral;
			Best.Heading = Segment.Start.Heading + Segment.Curvature * U;
			Best.Segment = Index;
		}
	}
	Best.Station = WrapStation(Best.Station);
	Best.Distance = FMath::Sqrt(BestDistanceSquared);
	return Best;
}

const FTrackRoad* FTrackDefinition::FindRoad(const FString& RoadId) const
{
	return Roads.FindByPredicate([&RoadId](const FTrackRoad& Road) { return Road.Id == RoadId; });
}

bool FTrackDefinition::Resolve(const FTrackPlacement& Placement, FTrackPose2D& OutPose) const
{
	const FTrackRoad* Road = FindRoad(Placement.Road);
	if (!Road)
	{
		return false;
	}
	OutPose = Road->PoseAt(Placement.Station).Offset(Placement.Lateral);
	OutPose.Heading = TwinFrames::WrapAngle(OutPose.Heading + FMath::DegreesToRadians(Placement.YawDeg));
	return true;
}

bool FTrackDefinition::IsInsideMat(double X, double Y, double Margin) const
{
	return FMath::Abs(X) <= 0.5 * MatSize.X - Margin && FMath::Abs(Y) <= 0.5 * MatSize.Y - Margin;
}

bool FTrackDefinition::LoadFromFile(const FString& FilePath, FTrackDefinition& Out, FString& OutError)
{
	TArray<uint8> Bytes;
	if (!FFileHelper::LoadFileToArray(Bytes, *FilePath))
	{
		OutError = FString::Printf(TEXT("cannot read track layout '%s'"), *FilePath);
		return false;
	}
	FSHAHash Hash;
	FSHA1::HashBuffer(Bytes.GetData(), Bytes.Num(), Hash.Hash);
	const FUTF8ToTCHAR Converted(reinterpret_cast<const ANSICHAR*>(Bytes.GetData()), Bytes.Num());
	const FString Text(Converted.Length(), Converted.Get());
	if (!LoadFromString(Text, TwinPaths::ProjectRelative(FilePath), Out, OutError))
	{
		return false;
	}
	Out.SourcePath = FilePath;
	Out.SourceSha1 = Hash.ToString().ToLower();
	return true;
}

bool FTrackDefinition::LoadFromString(const FString& Json, const FString& SourceName, FTrackDefinition& Out, FString& OutError)
{
	FTwinJsonReader R(SourceName);
	const TSharedPtr<FJsonObject> Root = R.ParseString(Json);
	if (!Root.IsValid())
	{
		OutError = R.ErrorSummary();
		return false;
	}
	R.Header(Root, TEXT("minicar-track"), 1);

	FTrackDefinition Track;
	Track.Id = R.String(Root, TEXT("id"), TEXT("$"));
	Track.Description = R.String(Root, TEXT("description"), TEXT("$"), FString());

	const TSharedPtr<FJsonObject> Mat = R.Object(Root, TEXT("mat"), TEXT("$"));
	const TArray<double> Size = R.Numbers(Mat, TEXT("size"), TEXT("$.mat"), 2);
	if (Size.Num() == 2)
	{
		Track.MatSize = FVector2D(Size[0], Size[1]);
		if (Size[0] <= 0.0 || Size[1] <= 0.0)
		{
			R.Error(TEXT("$.mat.size"), TEXT("must be > 0"));
		}
	}
	Track.PxPerM = R.Integer(Mat, TEXT("px_per_m"), TEXT("$.mat"));

	const TSharedPtr<FJsonObject> Arena = R.Object(Root, TEXT("arena"), TEXT("$"), false);
	Track.WallHeight = R.Positive(Arena, TEXT("wall_height"), TEXT("$.arena"), Track.WallHeight);
	Track.WallThickness = R.Positive(Arena, TEXT("wall_thickness"), TEXT("$.arena"), Track.WallThickness);

	const TArray<TSharedPtr<FJsonValue>> RoadValues = R.Array(Root, TEXT("roads"), TEXT("$"));
	if (RoadValues.Num() == 0)
	{
		R.Error(TEXT("$.roads"), TEXT("at least one road is required"));
	}
	for (int32 RoadIndex = 0; RoadIndex < RoadValues.Num(); ++RoadIndex)
	{
		const FString Where = FString::Printf(TEXT("$.roads[%d]"), RoadIndex);
		const TSharedPtr<FJsonObject> RoadObject = R.AsObject(RoadValues[RoadIndex], Where);
		FTrackRoad Road;
		Road.Id = R.String(RoadObject, TEXT("id"), Where);
		Road.bClosed = R.Bool(RoadObject, TEXT("closed"), Where, false);
		Road.LaneWidth = R.Positive(RoadObject, TEXT("lane_width"), Where);
		Road.Shoulder = R.Number(RoadObject, TEXT("shoulder"), Where, 0.0);

		const FString StartWhere = Where + TEXT(".start");
		const TSharedPtr<FJsonObject> StartObject = R.Object(RoadObject, TEXT("start"), Where);
		FTrackPose2D Pose{
			R.Number(StartObject, TEXT("x"), StartWhere),
			R.Number(StartObject, TEXT("y"), StartWhere),
			FMath::DegreesToRadians(R.Number(StartObject, TEXT("heading_deg"), StartWhere))};
		const FTrackPose2D StartPose = Pose;

		const TArray<TSharedPtr<FJsonValue>> SegmentValues = R.Array(RoadObject, TEXT("segments"), Where);
		double Station = 0.0;
		for (int32 SegmentIndex = 0; SegmentIndex < SegmentValues.Num(); ++SegmentIndex)
		{
			const FString SegmentWhere = FString::Printf(TEXT("%s.segments[%d]"), *Where, SegmentIndex);
			const TSharedPtr<FJsonObject> SegmentObject = R.AsObject(SegmentValues[SegmentIndex], SegmentWhere);
			const FString Type = R.String(SegmentObject, TEXT("type"), SegmentWhere);
			FTrackSegment Segment;
			if (Type == TEXT("line"))
			{
				Segment.Length = R.Positive(SegmentObject, TEXT("length"), SegmentWhere);
			}
			else if (Type == TEXT("arc"))
			{
				const double Radius = R.Positive(SegmentObject, TEXT("radius"), SegmentWhere);
				const double Angle = FMath::DegreesToRadians(R.Number(SegmentObject, TEXT("angle_deg"), SegmentWhere));
				if (Angle == 0.0 || Radius <= 0.0)
				{
					R.Error(SegmentWhere, TEXT("arc needs radius > 0 and a non-zero angle"));
					continue;
				}
				Segment.Length = Radius * FMath::Abs(Angle);
				Segment.Curvature = (Angle > 0.0 ? 1.0 : -1.0) / Radius;
			}
			else
			{
				R.Error(SegmentWhere + TEXT(".type"), FString::Printf(TEXT("unknown segment type '%s'"), *Type));
				continue;
			}
			Segment.Station = Station;
			Segment.Start = Pose;
			Pose = Segment.PoseAt(Segment.Length);
			Station = Segment.EndStation();
			Road.Segments.Add(Segment);
		}
		if (Road.Segments.Num() == 0)
		{
			R.Error(Where + TEXT(".segments"), TEXT("at least one segment is required"));
		}
		else if (Road.bClosed)
		{
			const double Gap = FMath::Sqrt(FMath::Square(Pose.X - StartPose.X) + FMath::Square(Pose.Y - StartPose.Y));
			const double HeadingGap = FMath::Abs(TwinFrames::WrapAngle(Pose.Heading - StartPose.Heading));
			if (Gap > ClosureTolerance || HeadingGap > ClosureTolerance)
			{
				R.Error(Where, FString::Printf(TEXT("road '%s' is marked closed but ends %.6f m / %.4f deg from its start"),
					*Road.Id, Gap, FMath::RadiansToDegrees(HeadingGap)));
			}
		}
		if (Track.FindRoad(Road.Id))
		{
			R.Error(TEXT("$.roads"), FString::Printf(TEXT("duplicate id '%s'"), *Road.Id));
		}
		Track.Roads.Add(MoveTemp(Road));
	}

	auto ReadStation = [&R, &Track](const TSharedPtr<FJsonObject>& Object, const FString& Where, FString& OutRoad, double& OutStation)
	{
		OutRoad = R.String(Object, TEXT("road"), Where);
		OutStation = R.Number(Object, TEXT("s"), Where);
		const FTrackRoad* Road = Track.FindRoad(OutRoad);
		if (!Road)
		{
			if (!OutRoad.IsEmpty())
			{
				R.Error(Where + TEXT(".road"), FString::Printf(TEXT("unknown road '%s'"), *OutRoad));
			}
		}
		else if (OutStation < 0.0 || OutStation > Road->Length())
		{
			R.Error(Where + TEXT(".s"), FString::Printf(TEXT("station %g outside road '%s' (0..%.4f m)"), OutStation, *OutRoad, Road->Length()));
		}
	};

	auto ReadPlacement = [&R, &ReadStation](const TSharedPtr<FJsonObject>& Object, const FString& Where)
	{
		FTrackPlacement Placement;
		ReadStation(Object, Where, Placement.Road, Placement.Station);
		Placement.Lateral = R.Number(Object, TEXT("lateral"), Where, 0.0);
		Placement.YawDeg = R.Number(Object, TEXT("yaw_deg"), Where, 0.0);
		return Placement;
	};

	TSet<FString> Ids;
	auto CheckUnique = [&R](TSet<FString>& Seen, const FString& Id, const FString& Where)
	{
		bool bAlreadyThere = false;
		Seen.Add(Id, &bAlreadyThere);
		if (bAlreadyThere)
		{
			R.Error(Where, FString::Printf(TEXT("duplicate id '%s'"), *Id));
		}
	};

	const TArray<TSharedPtr<FJsonValue>> StopLineValues = R.Array(Root, TEXT("stop_lines"), TEXT("$"), false);
	for (int32 Index = 0; Index < StopLineValues.Num(); ++Index)
	{
		const FString Where = FString::Printf(TEXT("$.stop_lines[%d]"), Index);
		const TSharedPtr<FJsonObject> Object = R.AsObject(StopLineValues[Index], Where);
		FTrackStopLine StopLine;
		StopLine.Id = R.String(Object, TEXT("id"), Where);
		ReadStation(Object, Where, StopLine.Road, StopLine.Station);
		StopLine.Width = R.Positive(Object, TEXT("width"), Where);
		StopLine.Lanes = R.String(Object, TEXT("lanes"), Where, TEXT("right"));
		if (StopLine.Lanes != TEXT("right") && StopLine.Lanes != TEXT("left") && StopLine.Lanes != TEXT("both"))
		{
			R.Error(Where + TEXT(".lanes"), TEXT("expected right, left or both"));
		}
		CheckUnique(Ids, StopLine.Id, TEXT("$.stop_lines"));
		Track.StopLines.Add(StopLine);
	}

	Ids.Reset();
	const TArray<TSharedPtr<FJsonValue>> CrosswalkValues = R.Array(Root, TEXT("crosswalks"), TEXT("$"), false);
	for (int32 Index = 0; Index < CrosswalkValues.Num(); ++Index)
	{
		const FString Where = FString::Printf(TEXT("$.crosswalks[%d]"), Index);
		const TSharedPtr<FJsonObject> Object = R.AsObject(CrosswalkValues[Index], Where);
		FTrackCrosswalk Crosswalk;
		Crosswalk.Id = R.String(Object, TEXT("id"), Where);
		ReadStation(Object, Where, Crosswalk.Road, Crosswalk.Station);
		Crosswalk.Length = R.Positive(Object, TEXT("length"), Where);
		Crosswalk.StripeWidth = R.Positive(Object, TEXT("stripe_width"), Where);
		Crosswalk.StripeGap = R.Positive(Object, TEXT("stripe_gap"), Where);
		CheckUnique(Ids, Crosswalk.Id, TEXT("$.crosswalks"));
		Track.Crosswalks.Add(Crosswalk);
	}

	Ids.Reset();
	const TArray<TSharedPtr<FJsonValue>> PropValues = R.Array(Root, TEXT("props"), TEXT("$"), false);
	for (int32 Index = 0; Index < PropValues.Num(); ++Index)
	{
		const FString Where = FString::Printf(TEXT("$.props[%d]"), Index);
		const TSharedPtr<FJsonObject> Object = R.AsObject(PropValues[Index], Where);
		FTrackProp Prop;
		Prop.Id = R.String(Object, TEXT("id"), Where);
		Prop.Type = R.String(Object, TEXT("type"), Where);
		Prop.StopLine = R.String(Object, TEXT("stop_line"), Where, FString());
		Prop.Placement = ReadPlacement(Object, Where);
		if (!Prop.StopLine.IsEmpty() && !Track.StopLines.ContainsByPredicate([&Prop](const FTrackStopLine& S) { return S.Id == Prop.StopLine; }))
		{
			R.Error(Where + TEXT(".stop_line"), FString::Printf(TEXT("unknown stop line '%s'"), *Prop.StopLine));
		}
		CheckUnique(Ids, Prop.Id, TEXT("$.props"));
		Track.Props.Add(Prop);
	}

	Track.Spawn = ReadPlacement(R.Object(Root, TEXT("spawn"), TEXT("$")), TEXT("$.spawn"));

	if (R.HasErrors())
	{
		OutError = R.ErrorSummary();
		return false;
	}
	Out = MoveTemp(Track);
	return true;
}

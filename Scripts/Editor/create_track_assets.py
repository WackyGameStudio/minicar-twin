"""Create the MiniCar Twin materials and the A_Track map (Unreal Editor Python).

Everything in these assets is generated here, so the binary assets can be rebuilt from text:

    UnrealEditor-Cmd.exe <path>/MiniCarTwin.uproject -run=pythonscript -script="<path>/Scripts/Editor/create_track_assets.py" -unattended -nullrhi

Assets (recreated on every run):
- /Game/TwinTrack/Materials/M_TrackMat  lit mat material, texture parameter "BaseTexture" (the baked mat print)
- /Game/TwinTrack/Materials/M_Proxy     lit proxy material, "Color" / "Roughness" / "Emissive" parameters
- /Game/Maps/A_Track                    sun + sky atmosphere + sky light, manual exposure, TrackBuilder at the origin

The track geometry itself is not stored in the map: the TrackBuilder actor reads tracks/layouts/<id>.json at runtime.
"""

import unreal

MATERIAL_DIR = "/Game/TwinTrack/Materials"
MAP_PATH = "/Game/Maps/A_Track"
TRACK_BUILDER_CLASS = "/Script/MiniCarTwin.TrackBuilder"

# Lighting: daylight scene; exposure fixed so frames are comparable (no eye adaptation)
SUN_LUX = 20000.0
SUN_PITCH_DEG = -50.0
SUN_YAW_DEG = 35.0
EXPOSURE_EV100 = 12.5

asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
mel = unreal.MaterialEditingLibrary
eal = unreal.EditorAssetLibrary


def log(message):
    unreal.log(f"[create_track_assets] {message}")


def recreate_material(name):
    path = f"{MATERIAL_DIR}/{name}"
    if eal.does_asset_exist(path):
        eal.delete_asset(path)
    material = asset_tools.create_asset(name, MATERIAL_DIR, unreal.Material, unreal.MaterialFactoryNew())
    if material is None:
        raise RuntimeError(f"could not create {path}")
    return material


def scalar(material, name, value, x, y):
    node = mel.create_material_expression(material, unreal.MaterialExpressionScalarParameter, x, y)
    node.set_editor_property("parameter_name", name)
    node.set_editor_property("default_value", value)
    return node


def vector(material, name, color, x, y):
    node = mel.create_material_expression(material, unreal.MaterialExpressionVectorParameter, x, y)
    node.set_editor_property("parameter_name", name)
    node.set_editor_property("default_value", unreal.LinearColor(*color))
    return node


def finish(material):
    mel.layout_material_expressions(material)
    mel.recompile_material(material)
    eal.save_loaded_asset(material)
    log(f"saved {material.get_path_name()}")


def create_track_mat():
    material = recreate_material("M_TrackMat")
    texture = mel.create_material_expression(material, unreal.MaterialExpressionTextureSampleParameter2D, -500, 0)
    texture.set_editor_property("parameter_name", "BaseTexture")
    texture.set_editor_property("texture", unreal.load_asset("/Engine/EngineResources/DefaultTexture"))
    texture.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_COLOR)
    mel.connect_material_property(texture, "RGB", unreal.MaterialProperty.MP_BASE_COLOR)
    mel.connect_material_property(scalar(material, "Roughness", 0.85, -300, 250), "", unreal.MaterialProperty.MP_ROUGHNESS)
    mel.connect_material_property(scalar(material, "Specular", 0.35, -300, 350), "", unreal.MaterialProperty.MP_SPECULAR)
    finish(material)


def create_proxy():
    material = recreate_material("M_Proxy")
    mel.connect_material_property(vector(material, "Color", (0.5, 0.5, 0.5, 1.0), -400, 0), "", unreal.MaterialProperty.MP_BASE_COLOR)
    mel.connect_material_property(scalar(material, "Roughness", 0.6, -400, 200), "", unreal.MaterialProperty.MP_ROUGHNESS)
    mel.connect_material_property(vector(material, "Emissive", (0.0, 0.0, 0.0, 1.0), -400, 300), "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    finish(material)


def spawn(actor_class, location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), label=None):
    pitch, yaw, roll = rotation
    actor = unreal.EditorLevelLibrary.spawn_actor_from_class(
        actor_class, unreal.Vector(*location), unreal.Rotator(roll=roll, pitch=pitch, yaw=yaw)
    )
    if actor is None:
        raise RuntimeError(f"could not spawn {actor_class}")
    if label:
        actor.set_actor_label(label)
    return actor


def create_map():
    if eal.does_asset_exist(MAP_PATH):
        eal.delete_asset(MAP_PATH)
    world = unreal.EditorLoadingAndSavingUtils.new_blank_map(False)
    if world is None:
        raise RuntimeError("could not create a blank map")

    sun = spawn(unreal.DirectionalLight, (0.0, 0.0, 600.0), (SUN_PITCH_DEG, SUN_YAW_DEG, 0.0), "Sun")
    light = sun.get_component_by_class(unreal.DirectionalLightComponent)
    light.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
    light.set_editor_property("intensity", SUN_LUX)
    light.set_editor_property("atmosphere_sun_light", True)
    light.set_editor_property("cast_shadows", True)

    spawn(unreal.SkyAtmosphere, (0.0, 0.0, 0.0), label="SkyAtmosphere")

    sky = spawn(unreal.SkyLight, (0.0, 0.0, 300.0), label="SkyLight")
    sky_light = sky.get_component_by_class(unreal.SkyLightComponent)
    sky_light.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
    sky_light.set_editor_property("real_time_capture", True)

    volume = spawn(unreal.PostProcessVolume, label="PostProcess")
    volume.set_editor_property("unbound", True)
    settings = volume.get_editor_property("settings")
    for name, value in (
        ("auto_exposure_method", unreal.AutoExposureMethod.AEM_MANUAL),
        ("auto_exposure_apply_physical_camera_exposure", False),
        ("auto_exposure_bias", -EXPOSURE_EV100),  # manual mode: exposure = 2^bias / 1.2, i.e. EV100 = -bias
        ("motion_blur_amount", 0.0),
    ):
        settings.set_editor_property(f"override_{name}", True)
        settings.set_editor_property(name, value)
    volume.set_editor_property("settings", settings)

    builder_class = unreal.load_class(None, TRACK_BUILDER_CLASS)
    if builder_class is None:
        raise RuntimeError(f"{TRACK_BUILDER_CLASS} not found; build the MiniCarTwin module first")
    spawn(builder_class, label="TrackBuilder")

    if not unreal.EditorLoadingAndSavingUtils.save_map(world, MAP_PATH):
        raise RuntimeError(f"could not save {MAP_PATH}")
    log(f"saved {MAP_PATH}")


def main():
    create_track_mat()
    create_proxy()
    create_map()
    log("done")


main()

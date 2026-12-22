"""One Button Prompt choice lists (subject types, artists, image types, ...).

Built once from the One Button config CSV, as the generator expects them.
"""

from ruinedfooocus.features.prompting.one_button.csv_reader import load_config_csv

insanitylevel = 5
subjects = ["all"]
subjectsubtypesobject = ["all"]
subjectsubtypeshumanoid = ["all"]
subjectsubtypesconcept = ["all"]
artists = [
    "all",
    "all (wild)",
    "none",
    "popular",
    "greg mode",
    "3D",
    "abstract",
    "angular",
    "anime",
    "architecture",
    "art nouveau",
    "art deco",
    "baroque",
    "bauhaus",
    "cartoon",
    "character",
    "children's illustration",
    "cityscape",
    "clean",
    "cloudscape",
    "collage",
    "colorful",
    "comics",
    "cubism",
    "dark",
    "detailed",
    "digital",
    "expressionism",
    "fantasy",
    "fashion",
    "fauvism",
    "figurativism",
    "gore",
    "graffiti",
    "graphic design",
    "high contrast",
    "horror",
    "impressionism",
    "installation",
    "landscape",
    "light",
    "line drawing",
    "low contrast",
    "luminism",
    "magical realism",
    "manga",
    "melanin",
    "messy",
    "monochromatic",
    "nature",
    "nudity",
    "photography",
    "pop art",
    "portrait",
    "primitivism",
    "psychedelic",
    "realism",
    "renaissance",
    "romanticism",
    "scene",
    "sci-fi",
    "sculpture",
    "seascape",
    "space",
    "stained glass",
    "still life",
    "storybook realism",
    "street art",
    "streetscape",
    "surrealism",
    "symbolism",
    "textile",
    "ukiyo-e",
    "vibrant",
    "watercolor",
    "whimsical",
]
imagetypes = [
    "all",
    "all - force multiple",
    "all - anime",
    "none",
    "photograph",
    "octane render",
    "digital art",
    "concept art",
    "painting",
    "portrait",
    "anime",
    "only other types",
    "only templates mode",
    "dynamic templates mode",
    "art blaster mode",
    "quality vomit mode",
    "color cannon mode",
    "unique art mode",
    "massive madness mode",
    "photo fantasy mode",
    "subject only mode",
    "fixed styles mode",
    "the tokinator",
]
genders = ["all", "male", "female"]

promptenhancelist = [
    ("None", "none"),
    ("Local chat model", "llama"),
]

generatevehicle = True
generateobject = True
generatefood = True
generatebuilding = True
generatespace = True
generateflora = True

generateanimal = True
generatebird = True
generatecat = True
generatedog = True
generateinsect = True
generatepokemon = True
generatemarinelife = True

generatemanwoman = True
generatemanwomanrelation = True
generatemanwomanmultiple = True
generatefictionalcharacter = True
generatenonfictionalcharacter = True
generatehumanoids = True
generatejob = True
generatefirstnames = True

generatelandscape = True
generatelocation = True
generatelocationfantasy = True
generatelocationscifi = True
generatelocationvideogame = True
generatelocationbiome = True
generatelocationcity = True

generateevent = True
generateconcepts = True
generatepoemline = True
generatesongline = True
generatecardname = True
generateepisodetitle = True
generateconceptmixer = True

config = load_config_csv()

for item in config:
    # objects
    if item[0] == "subject_vehicle" and item[1] != "on":
        generatevehicle = False
    if item[0] == "subject_object" and item[1] != "on":
        generateobject = False
    if item[0] == "subject_food" and item[1] != "on":
        generatefood = False
    if item[0] == "subject_building" and item[1] != "on":
        generatebuilding = False
    if item[0] == "subject_space" and item[1] != "on":
        generatespace = False
    if item[0] == "subject_flora" and item[1] != "on":
        generateflora = False
    # animals
    if item[0] == "subject_animal" and item[1] != "on":
        generateanimal = False
    if item[0] == "subject_bird" and item[1] != "on":
        generatebird = False
    if item[0] == "subject_cat" and item[1] != "on":
        generatecat = False
    if item[0] == "subject_dog" and item[1] != "on":
        generatedog = False
    if item[0] == "subject_insect" and item[1] != "on":
        generateinsect = False
    if item[0] == "subject_pokemon" and item[1] != "on":
        generatepokemon = False
    if item[0] == "subject_marinelife" and item[1] != "on":
        generatemarinelife = False
    # humanoids
    if item[0] == "subject_manwoman" and item[1] != "on":
        generatemanwoman = False
    if item[0] == "subject_manwomanrelation" and item[1] != "on":
        generatemanwomanrelation = False
    if item[0] == "subject_manwomanmultiple" and item[1] != "on":
        generatemanwomanmultiple = False
    if item[0] == "subject_fictional" and item[1] != "on":
        generatefictionalcharacter = False
    if item[0] == "subject_nonfictional" and item[1] != "on":
        generatenonfictionalcharacter = False
    if item[0] == "subject_humanoid" and item[1] != "on":
        generatehumanoids = False
    if item[0] == "subject_job" and item[1] != "on":
        generatejob = False
    if item[0] == "subject_firstnames" and item[1] != "on":
        generatefirstnames = False
    # landscape
    if item[0] == "subject_location" and item[1] != "on":
        generatelocation = False
    if item[0] == "subject_location_fantasy" and item[1] != "on":
        generatelocationfantasy = False
    if item[0] == "subject_location_scifi" and item[1] != "on":
        generatelocationscifi = False
    if item[0] == "subject_location_videogame" and item[1] != "on":
        generatelocationvideogame = False
    if item[0] == "subject_location_biome" and item[1] != "on":
        generatelocationbiome = False
    if item[0] == "subject_location_city" and item[1] != "on":
        generatelocationcity = False
    # concept
    if item[0] == "subject_event" and item[1] != "on":
        generateevent = False
    if item[0] == "subject_concept" and item[1] != "on":
        generateconcepts = False
    if item[0] == "poemline" and item[1] != "on":
        generatepoemline = False
    if item[0] == "songline" and item[1] != "on":
        generatesongline = False
    if item[0] == "subject_cardname" and item[1] != "on":
        generatecardname = False
    if item[0] == "subject_episodetitle" and item[1] != "on":
        generateepisodetitle = False
    if item[0] == "subject_conceptmixer" and item[1] != "on":
        generateconceptmixer = False

# build up all subjects we can choose based on the loaded config file
if (
    generatevehicle
    or generateobject
    or generatefood
    or generatebuilding
    or generatespace
    or generateflora
):
    subjects.append("--- object - all")
    if generateobject:
        subjects.append("object - generic")
    if generatevehicle:
        subjects.append("object - vehicle")
    if generatefood:
        subjects.append("object - food")
    if generatebuilding:
        subjects.append("object - building")
    if generatespace:
        subjects.append("object - space")
    if generateflora:
        subjects.append("object - flora")

if (
    generateanimal
    or generatebird
    or generatecat
    or generatedog
    or generateinsect
    or generatepokemon
    or generatemarinelife
):
    subjects.append("--- animal - all")
    if generateanimal:
        subjects.append("animal - generic")
    if generatebird:
        subjects.append("animal - bird")
    if generatecat:
        subjects.append("animal - cat")
    if generatedog:
        subjects.append("animal - dog")
    if generateinsect:
        subjects.append("animal - insect")
    if generatemarinelife:
        subjects.append("animal - marine life")
    if generatepokemon:
        subjects.append("animal - pokémon")

if (
    generatemanwoman
    or generatemanwomanrelation
    or generatefictionalcharacter
    or generatenonfictionalcharacter
    or generatehumanoids
    or generatejob
    or generatemanwomanmultiple
):
    subjects.append("--- human - all")
    if generatemanwoman:
        subjects.append("human - generic")
    if generatemanwomanrelation:
        subjects.append("human - relations")
    if generatenonfictionalcharacter:
        subjects.append("human - celebrity")
    if generatefictionalcharacter:
        subjects.append("human - fictional")
    if generatehumanoids:
        subjects.append("human - humanoids")
    if generatejob:
        subjects.append("human - job/title")
    if generatefirstnames:
        subjects.append("human - first name")
    if generatemanwomanmultiple:
        subjects.append("human - multiple")

if (
    generatelandscape
    or generatelocation
    or generatelocationfantasy
    or generatelocationscifi
    or generatelocationvideogame
    or generatelocationbiome
    or generatelocationcity
):
    subjects.append("--- landscape - all")
    if generatelocation:
        subjects.append("landscape - generic")
    if generatelocationfantasy:
        subjects.append("landscape - fantasy")
    if generatelocationscifi:
        subjects.append("landscape - sci-fi")
    if generatelocationvideogame:
        subjects.append("landscape - videogame")
    if generatelocationbiome:
        subjects.append("landscape - biome")
    if generatelocationcity:
        subjects.append("landscape - city")

if (
    generateevent
    or generateconcepts
    or generatepoemline
    or generatesongline
    or generatecardname
    or generateepisodetitle
    or generateconceptmixer
):
    subjects.append("--- concept - all")
    if generateevent:
        subjects.append("concept - event")
    if generateconcepts:
        subjects.append("concept - the x of y")
    if generatepoemline:
        subjects.append("concept - poem lines")
    if generatesongline:
        subjects.append("concept - song lines")
    if generatecardname:
        subjects.append("concept - card names")
    if generateepisodetitle:
        subjects.append("concept - episode titles")
    if generateconceptmixer:
        subjects.append("concept - mixer")


# do the same for the subtype subjects
# objects first
if generateobject:
    subjectsubtypesobject.append("generic objects")
if generatevehicle:
    subjectsubtypesobject.append("vehicles")
if generatefood:
    subjectsubtypesobject.append("food")
if generatebuilding:
    subjectsubtypesobject.append("buildings")
if generatespace:
    subjectsubtypesobject.append("space")
if generateflora:
    subjectsubtypesobject.append("flora")

# humanoids (should I review descriptions??)
if generatemanwoman:
    subjectsubtypeshumanoid.append("generic humans")
if generatemanwomanrelation:
    subjectsubtypeshumanoid.append("generic human relations")
if generatenonfictionalcharacter:
    subjectsubtypeshumanoid.append("celebrities e.a.")
if generatefictionalcharacter:
    subjectsubtypeshumanoid.append("fictional characters")
if generatehumanoids:
    subjectsubtypeshumanoid.append("humanoids")
if generatejob:
    subjectsubtypeshumanoid.append("based on job or title")
if generatefirstnames:
    subjectsubtypeshumanoid.append("based on first name")
if generatemanwomanmultiple:
    subjectsubtypeshumanoid.append("multiple humans")

# concepts
if generateevent:
    subjectsubtypesconcept.append("event")
if generateconcepts:
    subjectsubtypesconcept.append("the X of Y concepts")
if generatepoemline:
    subjectsubtypesconcept.append("lines from poems")
if generatesongline:
    subjectsubtypesconcept.append("lines from songs")
if generatecardname:
    subjectsubtypesconcept.append("names from card based games")
if generateepisodetitle:
    subjectsubtypesconcept.append("episode titles from tv shows")
if generateconceptmixer:
    subjectsubtypesconcept.append("concept mixer")


def options():
    """Every One Button choice list, for clients that build the options form."""
    from ruinedfooocus.features.prompting.one_button.one_button_presets import OneButtonPresets
    from ruinedfooocus.features.prompting.one_button.prompt_formats import FORMAT_CHOICES

    presets = OneButtonPresets()
    return dict(
        subjects=list(subjects),
        subtypes_object=list(subjectsubtypesobject),
        subtypes_humanoid=list(subjectsubtypeshumanoid),
        subtypes_concept=list(subjectsubtypesconcept),
        artists=list(artists),
        image_types=list(imagetypes),
        genders=list(genders),
        prompt_enhancements=list(promptenhancelist),
        formats=[{"label": label, "value": value} for label, value in FORMAT_CHOICES],
        presets=[presets.RANDOM_PRESET_OBP, *presets.opb_presets, presets.CUSTOM_OBP],
        own_presets=presets.own_names(),
        preset_values={name: dict(values) for name, values in presets.opb_presets.items()},
    )

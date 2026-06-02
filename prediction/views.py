import os
import json
import numpy as np
import base64
import tempfile
import uuid

from django.shortcuts import render, redirect
from django.conf import settings
import google.generativeai as genai
from .models import ChatMessage, CropPrediction
from django.core.files.storage import FileSystemStorage
from django.contrib.auth import login, authenticate, logout
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

_model = None
_class_names = None
_validation_model = None

# Minimum confidence threshold — below this = "not a crop leaf"
CROP_CONFIDENCE_THRESHOLD = 40.0


def _get_model_and_classes():
    global _model, _class_names
    if _model is not None and _class_names is not None:
        return _model, _class_names

    import tensorflow as tf
    from huggingface_hub import hf_hub_download

    model_path = os.path.join(settings.BASE_DIR, 'model', 'crop_model.keras')
    class_path = os.path.join(settings.BASE_DIR, 'model', 'class_names.json')

    if not os.path.exists(model_path) or not os.path.exists(class_path):
        os.makedirs(os.path.join(settings.BASE_DIR, 'model'), exist_ok=True)
        print("Downloading model from Hugging Face...")
        model_path = hf_hub_download(
            repo_id=settings.HF_MODEL_REPO,
            filename="crop_model.keras",
            local_dir=os.path.join(settings.BASE_DIR, 'model'),
            token=settings.HF_TOKEN or None
        )
        class_path = hf_hub_download(
            repo_id=settings.HF_MODEL_REPO,
            filename="class_names.json",
            local_dir=os.path.join(settings.BASE_DIR, 'model'),
            token=settings.HF_TOKEN or None
        )
        print("Model downloaded!")

    _model = tf.keras.models.load_model(model_path)
    with open(class_path, 'r') as f:
        _class_names = json.load(f)

    return _model, _class_names


def _is_image_a_plant(image_path):
    """
    Validates whether the image is actually a plant/leaf/fruit/vegetable
    using pre-trained MobileNetV2. Gracefully falls back to True if weights download fails.
    """
    global _validation_model
    import tensorflow as tf
    from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
    from PIL import Image
    import numpy as np

    if _validation_model is None:
        try:
            _validation_model = MobileNetV2(weights='imagenet')
        except Exception as e:
            print(f"Error loading validation model (MobileNetV2): {e}")
            return True

    try:
        img = Image.open(image_path).convert('RGB')
        img = img.resize((224, 224))
        x = np.array(img, dtype=np.float32)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)

        preds = _validation_model.predict(x, verbose=0)
        decoded = decode_predictions(preds, top=5)[0]

        # Standard plant, leaf, tree, flower, fruit, and agricultural keywords in ImageNet classes
        # matched as whole words to avoid sub-string false positives (e.g. 'spotlight' matching 'pot').
        plant_keywords = {
            'leaf', 'leaves', 'plant', 'plants', 'tree', 'trees', 'flower', 'flowers',
            'fruit', 'fruits', 'vegetable', 'vegetables', 'grass', 'sprout', 'seedling',
            'crop', 'crops', 'farm', 'greenhouse', 'garden', 'shrub', 'bush', 'foliage',
            'petal', 'bloom', 'blooms', 'apple', 'apples', 'grape', 'grapes', 'cherry',
            'cherries', 'peach', 'peaches', 'pepper', 'peppers', 'potato', 'potatoes',
            'tomato', 'tomatoes', 'strawberry', 'strawberries', 'blueberry', 'blueberries',
            'raspberry', 'raspberries', 'corn', 'maize', 'orange', 'oranges', 'lemon',
            'lemons', 'lime', 'limes', 'banana', 'bananas', 'pear', 'pears', 'fig', 'figs',
            'pineapple', 'pineapples', 'pomegranate', 'pomegranates', 'melon', 'melons',
            'squash', 'cabbage', 'cabbages', 'lettuce', 'spinach', 'cucumber', 'cucumbers',
            'zucchini', 'pumpkin', 'pumpkins', 'soybean', 'soybeans', 'wheat', 'sunflower',
            'sunflowers', 'rose', 'roses', 'daisy', 'daisies', 'orchid', 'orchids', 'tulip',
            'tulips', 'lily', 'lilies', 'fern', 'ferns', 'ivy', 'moss', 'potted', 'pot',
            'flowerpot', 'acorn', 'acorns', 'buckeye', 'chestnut', 'chestnuts', 'cardoon',
            'artichoke', 'artichokes', 'herb', 'herbs', 'flora'
        }

        for class_id, class_name, prob in decoded:
            name_lower = class_name.lower().replace('_', ' ').replace('-', ' ')
            words = name_lower.split()
            if any(w in plant_keywords for w in words):
                return True

        return False
    except Exception as e:
        print(f"Error in plant validation check: {e}")
        return True


def predict_disease(image_path):
    """
    Returns (plant, disease, confidence, is_crop_image)
    is_crop_image = False means the image is irrelevant / not a crop leaf.
    """
    from PIL import Image

    model, class_names = _get_model_and_classes()

    if model is None:
        return 'Unknown', 'Model Error', 0.0, False

    img = Image.open(image_path).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_index = int(np.argmax(predictions[0]))
    confidence = round(float(predictions[0][predicted_index]) * 100, 2)

    # ── Crop validation ──────────────────────────────────────────────────────
    # If the model is not confident enough, the image is likely NOT a crop leaf.
    if confidence < CROP_CONFIDENCE_THRESHOLD:
        return 'Unknown', 'Not a crop leaf', confidence, False

    # Check if the image is actually a plant/leaf/tree/fruit/vegetable
    if not _is_image_a_plant(image_path):
        return 'Unknown', 'Not a crop leaf', confidence, False

    predicted_class = class_names[predicted_index]
    parts = predicted_class.split('___')
    plant = parts[0].replace('_', ' ')
    disease = parts[1].replace('_', ' ') if len(parts) > 1 else 'Unknown'

    return plant, disease, confidence, True


# ─── Disease Info Dictionary ───────────────────────────────────────────────────
DISEASE_INFO = {
    "Apple Apple scab": {
        "description": "Apple scab is one of the most common and destructive diseases affecting apple trees worldwide. It is caused by the fungal pathogen Venturia inaequalis, which overwinters in fallen infected leaves on the ground. In spring, spores are released during rainy periods and carried by wind to newly developing leaves and fruit. The disease first appears as olive-green to dark brown velvety spots on the upper surface of leaves. As the infection progresses, leaves may curl, become distorted, and drop prematurely. On fruit, the fungus causes dark, rough, corky scab lesions that crack and deform the apple, making it unmarketable. Severe infections can cause complete defoliation by midsummer, weakening the tree and reducing fruit yield for multiple seasons.",
        "supplements": "Apply Mancozeb 75% WP (2g/L water) or Captan 50% WP (2.5g/L) as protective fungicide starting at green tip stage. For curative action, use Myclobutanil (0.5ml/L) or Dodine 65% WP (1g/L). Supplement with foliar Calcium Chloride (4g/L) spray to strengthen cell walls and reduce infection severity.",
        "prevention_steps": [
            "Plant scab-resistant apple varieties such as Liberty, Enterprise, or Prima to significantly reduce disease pressure",
            "Rake and destroy all fallen leaves in autumn to eliminate the primary source of overwintering fungal spores",
            "Prune trees annually to open the canopy and improve air circulation, which helps leaves dry quickly after rain",
            "Apply preventive fungicide sprays beginning at green tip stage and continue through petal fall on a 7-10 day schedule",
            "Avoid overhead irrigation systems that keep foliage wet for extended periods, favoring drip irrigation instead"
        ],
        "severity": "Medium"
    },
    "Apple Black rot": {
        "description": "Apple black rot is a serious fungal disease caused by Botryosphaeria obtusa that attacks the fruit, leaves, and bark of apple trees. The fungus enters the tree through wounds caused by insects, pruning cuts, or hail damage. On leaves, it produces characteristic 'frog-eye' leaf spots — small brown lesions with purple margins and a lighter tan center. On fruit, the infection begins as a small brown spot near the calyx end, which gradually enlarges in a series of concentric rings until the entire fruit turns black and becomes mummified. Bark cankers appear as sunken, reddish-brown areas on limbs that can girdle and kill branches.",
        "supplements": "Apply Captan 50% WP (2g/L water) or Thiophanate-methyl 70% WP (1g/L) during the growing season. Use copper-based fungicide like Copper Hydroxide 77% WP (2g/L) during dormant season. Apply Potassium Phosphite (3ml/L) as a foliar spray to boost the tree's natural defense mechanisms against fungal invasion.",
        "prevention_steps": [
            "Remove and burn all mummified fruit from trees and ground during winter cleanup to eliminate fungal inoculum",
            "Prune out all dead wood, cankers, and fire-blight-infected branches at least 15cm below visible infection",
            "Avoid injuring trees during cultivation and protect pruning wounds with wound sealant paste",
            "Apply dormant-season copper fungicide spray before bud break to reduce overwintering spore populations",
            "Maintain proper tree nutrition with balanced NPK fertilizer to keep trees vigorous and resistant to infection"
        ],
        "severity": "High"
    },
    "Apple Cedar apple rust": {
        "description": "Cedar apple rust is a unique fungal disease caused by Gymnosporangium juniperi-virginianae that requires two different host plants to complete its life cycle — apple trees and Eastern red cedar or juniper trees. In spring, large orange gelatinous galls on cedar trees release spores during rainy weather, which are carried by wind to infect apple leaves and fruit. On apple leaves, the disease appears as bright orange-yellow spots on the upper surface, while the underside develops tube-like fungal structures. Severely infected leaves drop early, weakening the tree, and infected fruit develops greenish-brown lesions near the calyx end.",
        "supplements": "Apply Myclobutanil (Rally) at 0.5ml/L water starting at pink bud stage and repeat every 7-10 days through petal fall. Alternatively, use Triadimefon (Bayleton) at 0.3g/L or Propiconazole (Tilt) at 0.5ml/L. Supplement with Zinc Sulfate foliar spray (2g/L) to improve leaf health and disease resistance.",
        "prevention_steps": [
            "Remove all Eastern red cedar and juniper trees within a 300-meter radius of your apple orchard if possible",
            "Plant rust-resistant apple varieties such as Redfree, Liberty, Freedom, or Enterprise",
            "Begin fungicide applications at pink bud stage before the first spring rains release cedar gall spores",
            "Scout cedar trees in late winter and physically remove brown galls before they produce orange spore horns in spring",
            "Maintain good tree nutrition and avoid excessive nitrogen fertilizer which produces soft, susceptible growth"
        ],
        "severity": "Medium"
    },
    "Apple healthy": {
        "description": "Your apple tree leaf appears healthy with no visible signs of disease, pest damage, or nutritional deficiency. The leaf shows normal green coloration, proper shape, and no spots, lesions, or discoloration. Healthy apple trees produce vigorous growth, abundant blossoms, and high-quality fruit when maintained with proper cultural practices. Continue monitoring your trees regularly throughout the growing season, as early detection of problems is key to effective management.",
        "supplements": "Continue regular fertilization with balanced NPK fertilizer (10-10-10) at 500g per tree in early spring. Apply foliar Calcium spray (Calcium Chloride 4g/L) during fruit development to prevent bitter pit. Use compost mulch around the base to maintain soil organic matter and beneficial microorganism activity.",
        "prevention_steps": [
            "Maintain a regular pruning schedule to ensure open canopy structure and good air circulation",
            "Apply dormant oil spray in late winter to control overwintering insect eggs and mites",
            "Keep the orchard floor clean by removing fallen fruit and leaves to prevent disease buildup",
            "Water trees at the base using drip irrigation rather than overhead sprinklers to keep foliage dry",
            "Monitor weekly for early signs of pest or disease problems and take action at the first sign of trouble"
        ],
        "severity": "None"
    },
    "Blueberry healthy": {
        "description": "Your blueberry plant leaf appears healthy with no visible signs of disease or pest damage. The leaf shows the characteristic deep green color and smooth texture of a thriving blueberry bush. Blueberries are acid-loving plants that perform best in well-drained, acidic soils with a pH between 4.5 and 5.5. Healthy blueberry plants produce abundant harvests of nutritious berries rich in antioxidants when maintained with proper soil acidity, adequate moisture, and good nutrition.",
        "supplements": "Apply Ammonium Sulfate fertilizer (30g per plant) in early spring to maintain soil acidity and provide nitrogen. Use Azalea/Rhododendron fertilizer (acid-forming type) at recommended rates. Supplement with Iron Sulfate (2g/L) foliar spray if leaves show interveinal chlorosis. Apply sulfur-based soil amendments if pH rises above 5.5.",
        "prevention_steps": [
            "Test soil pH annually and maintain it between 4.5-5.5 by adding elemental sulfur or peat moss as needed",
            "Apply 10-15cm of acidic mulch such as pine bark, pine needles, or sawdust around the base of plants",
            "Prune out old, unproductive canes (older than 6 years) annually to encourage vigorous new growth",
            "Provide consistent moisture with 2.5-5cm of water per week, using drip irrigation to avoid wet foliage",
            "Net plants during fruiting season to protect berries from birds, which can decimate an entire harvest"
        ],
        "severity": "None"
    },
    "Cherry (including sour) Powdery mildew": {
        "description": "Powdery mildew on cherry trees is caused by the fungal pathogen Podosphaera clandestina, which produces a distinctive white to gray powdery coating on leaves, young shoots, and developing fruit. Unlike most fungal diseases, powdery mildew thrives in warm, dry weather conditions with cool nights and does not require free water on leaf surfaces to infect. The fungus attacks young, actively growing tissues first, causing leaves to curl upward, become distorted, and develop a leathery texture. Severe infections stunt overall tree growth and reduce the next season's flower bud formation.",
        "supplements": "Apply Sulfur-based fungicide (Wettable Sulfur 3g/L) at first sign of white powdery patches. For resistant strains, use Myclobutanil (0.5ml/L) or Potassium Bicarbonate (5g/L) as an organic alternative. Apply Neem Oil (5ml/L) as a preventive spray during early shoot growth. Supplement with Potassium-rich fertilizer (Potassium Sulfate 2g/L foliar) to strengthen leaf cell walls.",
        "prevention_steps": [
            "Prune trees to maintain an open canopy structure that allows maximum air circulation through the branches",
            "Avoid excessive nitrogen fertilization which produces soft, succulent new growth highly susceptible to infection",
            "Remove and destroy infected shoot tips during the growing season to reduce spore production",
            "Apply preventive sulfur sprays starting when new shoot growth reaches 2-3cm in length",
            "Select powdery mildew-resistant cherry varieties when establishing new plantings"
        ],
        "severity": "Medium"
    },
    "Cherry (including sour) healthy": {
        "description": "Your cherry tree leaf appears healthy with no visible signs of disease, pest damage, or nutritional stress. The leaf displays normal size, shape, and green coloration typical of a well-maintained cherry tree. Healthy cherry trees are valued for their beautiful spring blossoms and delicious fruit production. Both sweet and sour cherry varieties benefit from proper care including regular pruning, balanced nutrition, and vigilant pest monitoring.",
        "supplements": "Apply balanced fertilizer (10-10-10) at 250g per tree in early spring before bud break. Supplement with Calcium Nitrate (15g/L) during fruit development to improve fruit firmness and shelf life. Use Boron (Borax 1g/L) foliar spray at bloom time to improve fruit set. Apply compost or well-rotted manure as mulch.",
        "prevention_steps": [
            "Prune trees annually during the dormant season to remove crossing branches and maintain an open vase shape",
            "Apply dormant copper spray (Copper Hydroxide 3g/L) in late winter before bud swell to prevent bacterial canker",
            "Monitor regularly for cherry fruit fly, aphids, and other pests throughout the growing season",
            "Avoid wounding trees during cultivation as wounds provide entry points for bacterial and fungal pathogens",
            "Water deeply but infrequently to encourage deep root growth and avoid waterlogged soil conditions"
        ],
        "severity": "None"
    },
    "Corn (maize) Cercospora leaf spot Gray leaf spot": {
        "description": "Gray leaf spot (GLS) is one of the most damaging foliar diseases of corn worldwide, caused by the fungal pathogen Cercospora zeae-maydis. The disease produces distinctive rectangular, gray to tan lesions that run parallel to the leaf veins, giving them a characteristic blocky appearance. These lesions typically appear first on lower leaves and progress upward through the canopy. In severe cases, lesions coalesce and can kill entire leaves, dramatically reducing photosynthesis during the critical grain-filling period. The fungus survives in corn residue and produces spores during warm, humid weather.",
        "supplements": "Apply Azoxystrobin (Quadris) at 0.75ml/L or Pyraclostrobin (Headline) at 0.6ml/L at first sign of lesions. For preventive control, use Propiconazole (Tilt) at 0.5ml/L at VT (tasseling) stage. Supplement with Potassium Chloride (KCl) fertilizer at 100kg/ha to strengthen stalk and leaf tissue against fungal penetration.",
        "prevention_steps": [
            "Practice crop rotation with non-host crops such as soybeans, wheat, or legumes for at least one year between corn plantings",
            "Select corn hybrids with high GLS resistance ratings from seed catalogs for fields with a history of this disease",
            "Incorporate corn residue through tillage after harvest to accelerate decomposition and reduce overwintering inoculum",
            "Apply foliar fungicide at VT/R1 (tasseling/silking) stage when disease pressure is moderate to high",
            "Avoid planting corn adjacent to last year's corn fields where wind-blown spores can initiate early infections"
        ],
        "severity": "High"
    },
    "Corn (maize) Common rust ": {
        "description": "Common rust of corn is caused by the fungal pathogen Puccinia sorghi, which produces characteristic small, circular to elongated, brick-red to cinnamon-brown pustules on both upper and lower leaf surfaces. The pustules rupture the leaf epidermis and release thousands of powdery reddish-brown spores that spread via wind. The disease typically appears in mid-season when cool, humid weather prevails. While individual pustules cause minimal damage, heavy infections can cover large portions of leaf tissue, reducing photosynthetic capacity and resulting in yield losses of up to 40% in susceptible hybrids.",
        "supplements": "Apply Mancozeb 75% WP (2.5g/L water) as a protective fungicide when first pustules appear. For curative treatment, use Propiconazole (Tilt) at 0.5ml/L or Tebuconazole at 0.6ml/L. Supplement with foliar Zinc Sulfate (2g/L) and Manganese Sulfate (1.5g/L) to boost the plant's natural disease resistance mechanisms.",
        "prevention_steps": [
            "Plant rust-resistant corn hybrids — check seed company resistance ratings specifically for common rust before purchasing",
            "Plant early in the season to allow crops to mature before peak rust spore dispersal period in late summer",
            "Scout fields weekly starting at V8 stage and apply fungicide if 1% or more of leaf area shows pustules before tasseling",
            "Maintain balanced soil fertility with adequate potassium (K) which helps plants resist fungal infections",
            "Remove volunteer corn plants and grassy weeds around fields that can serve as alternate hosts for the rust fungus"
        ],
        "severity": "Medium"
    },
    "Corn (maize) Northern Leaf Blight": {
        "description": "Northern Leaf Blight (NLB) is a destructive foliar disease of corn caused by the fungal pathogen Exserohilum turcicum. It produces large, cigar-shaped, gray-green to tan lesions that can reach 3-15 cm in length on corn leaves. The disease typically starts on lower leaves and moves upward as spores are splashed or carried by wind. When infection occurs before or during tasseling, yield losses can exceed 50% as the disease destroys the photosynthetic tissue needed for grain filling. The pathogen survives in corn debris and thrives in moderate temperatures with heavy dew or frequent rainfall.",
        "supplements": "Apply Azoxystrobin + Propiconazole combination fungicide (0.75ml/L) at first sign of lesions on mid-canopy leaves. Alternatively, use Pyraclostrobin (Headline) at 0.6ml/L for both preventive and curative action. Supplement with Silicon-based fertilizer (Potassium Silicate 3ml/L foliar) to physically reinforce leaf cell walls against fungal penetration.",
        "prevention_steps": [
            "Select corn hybrids with strong NLB resistance — look for Ht1, Ht2, Ht3, or HtN resistance genes in seed catalogs",
            "Practice a minimum 2-year crop rotation away from corn to allow infected residue to fully decompose",
            "Use tillage to bury corn residue after harvest, which significantly reduces the survival of overwintering fungal spores",
            "Apply foliar fungicide at tasseling stage (VT-R1) if more than 50% of plants show lesions on the third leaf below the ear",
            "Avoid late planting dates that expose the crop to peak spore release periods during the critical reproductive stages"
        ],
        "severity": "High"
    },
    "Corn (maize) healthy": {
        "description": "Your corn (maize) plant leaf appears healthy with no visible signs of disease, pest damage, or nutritional deficiency. The leaf shows the expected deep green color, smooth texture, and upright posture of a well-nourished corn plant. Healthy corn plants develop a strong root system, thick stalks, and broad leaves that maximize photosynthesis for optimal grain production. Continue regular field scouting to detect any emerging problems early.",
        "supplements": "Apply Urea (46-0-0) at 150kg/ha as side-dress at V6 stage for optimal nitrogen nutrition. Use DAP (18-46-0) at 100kg/ha at planting for phosphorus needs. Supplement with Zinc Sulfate (ZnSO4 25kg/ha) if soil zinc levels are below 1ppm, as corn is highly responsive to zinc. Apply foliar micronutrient mix containing Boron, Manganese, and Iron during vegetative growth.",
        "prevention_steps": [
            "Follow recommended plant population and row spacing for your specific hybrid to optimize light interception and air flow",
            "Apply balanced NPK fertilization based on soil test results to avoid both deficiency and excess nutrient stress",
            "Scout fields weekly from V6 stage onward for early detection of insects (corn borer, armyworm) and diseases",
            "Manage weeds early to reduce competition for water, nutrients, and light during the critical first 6 weeks after emergence",
            "Practice crop rotation with soybeans or other legumes to break disease and pest cycles and improve soil nitrogen"
        ],
        "severity": "None"
    },
    "Grape Black rot": {
        "description": "Grape black rot is a devastating fungal disease caused by Guignardia bidwellii that can destroy up to 80% of a grape crop in a single season if left unmanaged. The fungus attacks leaves, shoots, tendrils, and developing fruit. On leaves, it produces small brown circular lesions with dark borders. The most destructive phase occurs on fruit — infected berries initially show a small white spot that rapidly enlarges, turning the entire berry brown, then hard, black, and shriveled into a characteristic mummy. These mummified berries overwinter and produce millions of spores the following spring.",
        "supplements": "Apply Mancozeb 75% WP (2.5g/L) or Myclobutanil (0.4ml/L) starting at shoot length of 15-20cm and repeat every 10-14 days through veraison. For organic vineyards, use Copper Hydroxide (2g/L) combined with Sulfur (3g/L). Supplement with Calcium foliar spray (Calcium Chloride 3g/L) to strengthen berry skin and reduce susceptibility to infection.",
        "prevention_steps": [
            "Remove and destroy all mummified berries from vines and ground during winter pruning — this is the single most important control step",
            "Prune vines to maintain an open canopy with good sunlight penetration and air circulation to speed drying of fruit and foliage",
            "Begin fungicide applications early when shoots reach 15-20cm and continue on a regular 10-14 day schedule through veraison",
            "Remove fallen leaves and infected tendrils from the vineyard floor to reduce sources of overwintering inoculum",
            "Avoid overhead irrigation and ensure proper drainage to minimize the duration of wetness on fruit surfaces"
        ],
        "severity": "High"
    },
    "Grape Esca (Black Measles)": {
        "description": "Esca, also known as Black Measles, is one of the most complex and destructive grapevine trunk diseases worldwide. It is caused by a consortium of wood-infecting fungi including Phaeomoniella chlamydospora and Phaeoacremonium aleophilum that colonize the woody vascular tissue. The disease produces a striking 'tiger-stripe' pattern on leaves — alternating bands of green, yellow, and brown tissue. On berries, dark spots and cracks develop. Internally, the wood shows dark streaking and soft, spongy decay. Esca can manifest as slow chronic decline or sudden 'apoplexy' where a vine wilts and dies within days. There is currently no cure.",
        "supplements": "No curative fungicide exists for Esca. Apply Trichoderma-based biocontrol agents (such as Trichoderma harzianum) to pruning wounds immediately after cutting to prevent new infections. Use wound sealant paste containing Boric Acid on large pruning cuts. Supplement vine nutrition with Magnesium Sulfate (2g/L foliar) and seaweed extract to support overall vine vigor.",
        "prevention_steps": [
            "Protect all pruning wounds immediately after cutting by applying wound sealant paste or Trichoderma biocontrol products",
            "Prune during dry weather to reduce the chance of spore entry into fresh wounds and delay pruning as late as possible",
            "Always sterilize pruning tools with 70% alcohol or 10% bleach solution between each vine to prevent pathogen spread",
            "Remove and burn severely infected vines promptly to prevent them from becoming a source of spores for healthy neighbors",
            "Consider trunk renewal surgery (cutting below the infected wood) for mildly affected vines as a last resort salvage technique"
        ],
        "severity": "Severe"
    },
    "Grape Leaf blight (Isariopsis Leaf Spot)": {
        "description": "Grape leaf blight, also known as Isariopsis leaf spot, is a fungal disease caused by Pseudocercospora vitis that primarily affects grapevine leaves. It produces angular dark brown to reddish-brown spots that are often delimited by leaf veins. As the disease progresses, spots may coalesce, causing large areas of leaf tissue to turn brown and die. Severely infected leaves drop prematurely, weakening the vine and exposing grape clusters to sunburn damage. The disease is most prevalent in warm, humid growing regions with poor air circulation and dense canopy growth.",
        "supplements": "Apply Copper Oxychloride (3g/L water) or Mancozeb 75% WP (2.5g/L) at first appearance of spots and repeat every 14 days. For systemic protection, use Carbendazim 50% WP (1g/L) alternating with contact fungicides. Supplement with Potassium Sulfate (3g/L foliar) to improve leaf health and overall vine resistance to fungal attack.",
        "prevention_steps": [
            "Practice proper canopy management by leaf-pulling and shoot positioning to maximize air flow and sunlight exposure",
            "Remove and compost infected fallen leaves from the vineyard floor after harvest to reduce overwintering spore inoculum",
            "Avoid excessive nitrogen fertilization that produces dense, soft canopy growth highly susceptible to fungal infection",
            "Ensure adequate vine spacing at planting to allow for proper air movement between rows and within vine canopies",
            "Apply preventive fungicide sprays before the onset of warm, humid weather conditions that favor disease development"
        ],
        "severity": "Medium"
    },
    "Grape healthy": {
        "description": "Your grapevine leaf appears healthy with no visible signs of disease, pest damage, or nutritional deficiency. The leaf shows normal green coloration, proper shape with defined lobes, and no spots or discoloration. Healthy grapevines are essential for producing high-quality fruit with optimal sugar content and flavor. Grapevines can remain productive for decades when properly managed with regular pruning, balanced nutrition, and effective pest monitoring programs.",
        "supplements": "Apply balanced vineyard fertilizer (12-12-17) at 200g per vine in early spring. Supplement with Epsom Salt (Magnesium Sulfate 2g/L) foliar spray at bloom and veraison to prevent magnesium deficiency. Use Potassium Sulfate (3g/L foliar) during fruit ripening to improve sugar accumulation. Apply compost mulch to maintain soil organic matter.",
        "prevention_steps": [
            "Prune vines according to the appropriate training system to maintain optimal canopy density",
            "Monitor soil moisture regularly and provide 25-50mm of water per week during dry periods using drip irrigation",
            "Scout vines weekly for early signs of powdery mildew, downy mildew, black rot, and insect pests throughout the season",
            "Maintain clean vineyard floor management to reduce habitat for disease inoculum and pest overwintering",
            "Apply dormant-season lime sulfur spray to reduce overwintering mite, insect, and fungal populations"
        ],
        "severity": "None"
    },
    "Orange Haunglongbing (Citrus greening)": {
        "description": "Citrus greening, also known as Huanglongbing (HLB), is one of the most devastating citrus plant diseases in the world. It is caused by the vector-transmitted bacterium Candidatus Liberibacter asiaticus, which is spread by the Asian citrus psyllid (Diaphorina citri). The disease affects the vascular system of the citrus trees, blocking the flow of nutrients. Leaves show a characteristic asymmetrical blotchy yellow mottling pattern. The fruit produced is often small, lopsided, poorly colored, and has an extremely bitter or salty taste, rendering it completely unmarketable. There is currently no known cure for the disease, and infected trees slowly decline and die within a few years.",
        "supplements": "Apply foliar sprays of secondary nutrients and micronutrients, specifically Zinc Sulfate (2.5g/L), Manganese Sulfate (2.0g/L), and Iron Chelates (1.5g/L) to help symptomatic trees maintain productivity. Supplement with Potassium Phosphite (3ml/L) to enhance the systemic defense response of the tree.",
        "prevention_steps": [
            "Use only certified disease-free citrus budwood and nursery stock for new plantings",
            "Monitor and control Asian citrus psyllids using target insecticides or biological control agents like Tamarixia radiata",
            "Inspect orchards monthly and immediately remove and destroy (burn or bury) any trees showing confirmed symptoms of HLB",
            "Apply balanced nitrogen and potassium fertilizers to boost the vigor of surrounding non-symptomatic trees",
            "Eradicate host plants such as Murraya paniculata (orange jasmine) within the vicinity of the citrus orchard"
        ],
        "severity": "Severe"
    },
    "Peach Bacterial spot": {
        "description": "Peach bacterial spot is a significant disease caused by the bacterium Xanthomonas arboricola pv. pruni that affects peaches, nectarines, plums, and apricots. It primarily causes small, water-soaked, angular spots on the leaves, which eventually turn dark brown or black and drop out, creating a 'shot-hole' appearance. Severe defoliation weakens the tree, reduces fruit size, and exposes branches to sunburn. On the fruit, the bacterium causes dark, sunken spots that crack open, facilitating secondary fungal infections and significantly decreasing fruit quality.",
        "supplements": "Apply Copper Hydroxide (2g/L) or Copper Oxychloride (2.5g/L) as a protective bactericide during the dormant season and early spring. Apply Oxytetracycline (Mycoshield at 1.5g/L) during the active growing season to reduce bacterial populations. Supplement with foliar Zinc and Boron (1.5g/L) during pre-bloom to improve tissue integrity.",
        "prevention_steps": [
            "Plant peach varieties that possess high natural resistance to bacterial spot, such as Redhaven, Loring, or Bellaire",
            "Prune trees during the dormant season to open the canopy, which allows fast leaf drying after rain",
            "Avoid using overhead irrigation systems that keep the foliage wet and promote rapid bacterial spread",
            "Apply dormant-season copper sprays starting at leaf drop in autumn to prevent bacterial entry into leaf scars",
            "Maintain balanced soil fertility and avoid excessive nitrogen applications that promote overly lush, susceptible growth"
        ],
        "severity": "Medium"
    },
    "Peach healthy": {
        "description": "The peach leaf appears exceptionally healthy, demonstrating normal physiological greening, smooth edges, and no signs of bacterial or fungal infection. Healthy peach trees are highly productive, producing beautiful pink spring blossoms and succulent, sweet fruit. Proper horticultural management, including regular pruning, pest prevention, and balanced nutrient inputs, is crucial to preserving the pristine condition of these trees throughout their lifespan.",
        "supplements": "Apply balanced NPK fertilizer (15-15-15) at 400g per tree in early spring to support vegetative growth. Supplement with foliar Calcium Nitrate (3g/L) during fruit development to prevent fruit softening. Spread compost or aged organic manure around the tree base to enrich soil microbes.",
        "prevention_steps": [
            "Prune annually during late winter to remove dead or crossing branches and keep the center of the tree open to light",
            "Apply preventive dormant oil and copper sprays in early spring to suppress overwintering insect eggs and fungal spores",
            "Remove any fallen leaves or rotting fruit from the orchard floor to eliminate potential nesting sites for pathogens",
            "Use drip irrigation to deliver water directly to the root zone, keeping the foliage dry and free from moisture stress",
            "Monitor leaves and developing peaches weekly for early warning signs of pests like aphids, borers, or brown rot"
        ],
        "severity": "None"
    },
    "Pepper, bell Bacterial spot": {
        "description": "Bacterial spot on bell peppers is a serious, widespread disease caused by the bacterial pathogen Xanthomonas campestris pv. vesicatoria. The disease thrives in warm, wet conditions, spreading rapidly through rain splash, overhead watering, and physical handling of wet plants. Symptoms begin as small, water-soaked lesions on the undersides of leaves, which quickly enlarge, turn dark brown, and develop yellow halos. Affected leaves drop prematurely, exposing developing peppers to sunscald. On fruit, raised, scab-like, blistered spots appear, making the peppers unmarketable.",
        "supplements": "Apply Copper Hydroxide 77% WP (2g/L) mixed with Mancozeb (2.5g/L) as a tank-mix to enhance bactericidal efficacy. Supplement with foliar application of Potassium Hydrogen Carbonate (3g/L) or Neem oil (5ml/L) to strengthen leaf surfaces and reduce bacterial penetration.",
        "prevention_steps": [
            "Purchase and plant only certified disease-free pepper seeds and healthy, vigorous greenhouse transplants",
            "Practice a 2-3 year crop rotation sequence, avoiding fields previously planted with peppers, tomatoes, or eggplants",
            "Avoid working in pepper fields, pruning, or harvesting when the plants are wet with dew or rain",
            "Use drip irrigation or soaker hoses to apply water directly to the soil and keep leaf surfaces dry",
            "Clean and sanitize all stakes, tools, and harvest crates with a 10% bleach solution before and after use"
        ],
        "severity": "Medium"
    },
    "Pepper, bell healthy": {
        "description": "Your bell pepper plant leaf is completely healthy, showing a vibrant green coloration, firm leaf turgor, and perfect physiological development. Healthy bell pepper plants produce crisp, sweet, thick-walled fruits rich in Vitamin C. Continuing with current proactive cultural practices will ensure maximum photosynthesis, strong plant development, and a bountiful pepper harvest throughout the season.",
        "supplements": "Apply a balanced water-soluble NPK fertilizer (20-20-20) at 2g/L every two weeks during the active growth phase. Supplement with Calcium Nitrate (3g/L) to prevent blossom-end rot in developing peppers. Use humic acid soil drench to promote vigorous root development.",
        "prevention_steps": [
            "Maintain a consistent watering schedule, ensuring the soil remains moist but not waterlogged to prevent root rot",
            "Apply a thick layer of organic mulch like clean straw or compost to conserve soil moisture and prevent soil splashing",
            "Scout pepper plants twice weekly for signs of insect vectors like aphids or whiteflies that transmit viral diseases",
            "Provide sturdy stakes or pepper cages early in the season to support the heavy fruit load and keep branches off the ground",
            "Remove weeds from around the pepper bed regularly as they compete for nutrients and harbor insect pests"
        ],
        "severity": "None"
    },
    "Potato Early blight": {
        "description": "Potato early blight is a common fungal disease caused by Alternaria solani. It primarily attacks older, mature leaves near the bottom of the plant. The disease is characterized by dark brown to black circular spots with concentric rings, creating a distinctive 'target-board' or 'bulls-eye' pattern. Over time, these spots are surrounded by chlorotic yellow halos. Warm temperatures combined with alternating wet and dry foliage conditions favor early blight development. Severe infections lead to extensive defoliation, premature plant death, and significantly reduced potato tuber yields.",
        "supplements": "Apply Chlorothalonil 75% WP (2g/L) or Mancozeb 80% WP (2.5g/L) on a 7-10 day preventive schedule. For curative action, use Azoxystrobin (0.8ml/L) or Difenoconazole (0.5ml/L). Supplement with foliar sprays of Potassium Silicate (2ml/L) to strengthen the leaf epidermal layer.",
        "prevention_steps": [
            "Plant certified disease-free seed potatoes obtained from reputable growers to ensure a healthy start",
            "Practice a 3-4 year crop rotation schedule with non-solanaceous crops such as corn, wheat, or pasture grasses",
            "Apply nitrogen and potassium fertilizer appropriately to maintain crop vigor, as stressed plants are highly susceptible",
            "Manage irrigation to minimize the length of time potato leaves remain wet; water in the early morning",
            "Destroy or deeply bury all crop residues and volunteer potato plants immediately after harvest to eliminate overwintering spores"
        ],
        "severity": "Medium"
    },
    "Potato Late blight": {
        "description": "Potato late blight is an extremely destructive disease caused by the oomycete pathogen Phytophthora infestans. It is famous for causing the historic Irish Potato Famine in the 1840s. The disease flourishes in cool, wet, highly humid conditions, spreading with alarming speed. It starts as water-soaked, dark green to purplish-black lesions on leaves and stems. In humid weather, a delicate white fuzzy growth of fungal-like structures appears on the undersides of the leaves. If left untreated, late blight can destroy an entire potato field in just a few days, turning leaves into a rotten, black mass. The pathogen also infects tubers, causing a dry, reddish-brown rot that ruins the harvest.",
        "supplements": "Apply Metalaxyl-M (Ridomil Gold at 2g/L) or Cymoxanil + Mancozeb (2.5g/L) immediately upon first detection. For preventive protection, use Fluazinam (1.5ml/L) or Copper Hydroxide (2.5g/L). Supplement with Potassium Phosphite (3ml/L) as a foliar drench to trigger systemic acquired resistance.",
        "prevention_steps": [
            "Plant late-blight-resistant potato varieties such as Defender, Jacqueline Lee, or Kennebec",
            "Always plant certified, disease-free seed potatoes and discard any seed tubers showing internal discolored rot",
            "Scout fields daily during cool, rainy weather, paying close attention to low-lying, poorly drained areas",
            "Hill soil high around the potato plants; a thick layer of soil acts as a physical barrier, preventing spores from washing down to the tubers",
            "Destroy and discard all infected plants immediately—never compost late-blight-infected material, as the spores can survive"
        ],
        "severity": "Severe"
    },
    "Potato healthy": {
        "description": "The potato plant leaf displays excellent health, featuring a deep green color, uniform texture, and robust growth. Starch accumulation and physiological development are proceeding optimally. Healthy potato plants have a strong canopy capable of maximizing sunlight interception, leading to a high yield of high-quality tubers underground. Sustaining proper moisture levels and balanced soil nutrition is key to keeping the crop in this top-tier state.",
        "supplements": "Apply balanced NPK fertilizer (10-20-20) at planting and side-dress with Ammonium Nitrate (100kg/ha) at tuber initiation. Supplement with foliar Zinc and Magnesium Sulfate (2g/L) to enhance photosynthesis and starch synthesis. Use bio-stimulants containing humic acids.",
        "prevention_steps": [
            "Implement a strict 3-year crop rotation program to prevent soil-borne pathogens and pests from building up in the soil",
            "Ensure optimal soil drainage and avoid over-irrigation, which can cause seed piece decay and root diseases",
            "Maintain a clean field environment by eradicating volunteer potatoes and solanaceous weeds like nightshade",
            "Apply a protective straw mulch to regulate soil temperatures, conserve moisture, and prevent soil splash onto foliage",
            "Scout plants twice weekly for insect pests like potato beetles, flea beetles, and aphids, taking prompt control actions"
        ],
        "severity": "None"
    },
    "Raspberry healthy": {
        "description": "The raspberry leaf is in pristine condition, showing normal green leaf expansion, clean margins, and no symptoms of fungal leaf spots, rusts, or viral mosaic patterns. Healthy raspberry plants produce sweet, delicate, antioxidant-rich berries on biennial canes. Good cane management, appropriate fertilization, and excellent soil drainage are primary factors in keeping raspberry plantings healthy, productive, and disease-free for many years.",
        "supplements": "Apply a well-balanced organic compost or well-rotted manure (5cm layer) around the base of plants in early spring. Supplement with balanced fertilizer (10-10-10) at 150g per meter of row. Apply foliar Iron Sulfate (2g/L) if leaves show early yellowing between veins.",
        "prevention_steps": [
            "Prune out floricanes (fruiting canes) immediately after they finish harvesting to improve air circulation and reduce disease",
            "Keep raspberry rows narrowed to 30-45cm in width and thin out excess new primocanes to prevent dense, humid pockets",
            "Provide a sturdy trellis system to keep canes upright, off the ground, and easily dryable by wind",
            "Water at the base of the plant using drip irrigation rather than overhead sprinklers to prevent cane and leaf diseases",
            "Mulch the root zone with wood chips or clean straw to suppress weeds and maintain cool, moist soil conditions"
        ],
        "severity": "None"
    },
    "Soybean healthy": {
        "description": "Your soybean leaf is completely healthy, displaying a bright, uniform green color, smooth foliage, and no signs of bacterial blight, rust, or viral mosaic. Healthy soybeans are high-nitrogen-fixing legume crops that play a vital role in global food security and soil health. Thriving soybean crops exhibit rapid canopy closure, which suppresses weeds and maximizes yield potential for oil and protein production.",
        "supplements": "Ensure the seed is inoculated with Bradyrhizobium japonicum at planting to optimize natural nitrogen fixation. Supplement with foliar Potassium Monophosphate (3g/L) and Boron (1g/L) during the R1-R3 flowering stages to improve pod set and seed filling. Apply Sulfur-containing fertilizers if soil is deficient.",
        "prevention_steps": [
            "Rotate soybeans annually with non-leguminous crops like corn or wheat to disrupt insect and disease cycles",
            "Select high-yielding soybean varieties with built-in genetic resistance to Phytophthora root rot and soybean cyst nematode",
            "Use appropriate row spacing (typically 38-76cm) to optimize air flow through the plant canopy and speed leaf drying",
            "Manage weeds early in the season to prevent them from competing for water, nutrients, and sunlight",
            "Scout crops weekly, looking specifically for defoliating insects like Japanese beetles or soybean aphids"
        ],
        "severity": "None"
    },
    "Squash Powdery mildew": {
        "description": "Squash powdery mildew is a highly prevalent fungal disease caused by Podosphaera xanthii or Erysiphe cichoracearum. It is easily identified by the appearance of white, powdery, talcum-like spots on the upper and lower surfaces of leaves, stems, and leaf petioles. Unlike many other fungal pathogens, powdery mildew can grow and spread in dry, warm conditions and does not require free water to infect leaves. As the infection covers the leaves, they lose their green color, turn yellow, become dry and brittle, and die. Severe defoliation exposes the developing squash to sunscald and reduces fruit sweetness and yield.",
        "supplements": "Apply Wettable Sulfur (3g/L) or Potassium Bicarbonate (5g/L) as an effective, low-toxicity curative spray. For systemic action, use Myclobutanil (0.5ml/L) or Azoxystrobin (0.75ml/L). Supplement with foliar sprays of Neem Oil (5ml/L) to prevent spore germination.",
        "prevention_steps": [
            "Select and plant powdery-mildew-resistant squash varieties (look for PM-resistant symbols in seed catalogs)",
            "Provide wide spacing (at least 90-120cm) between squash plants to allow excellent air circulation and sunlight exposure",
            "Plant squash in full-sun locations; shady areas create a microclimate highly favorable to powdery mildew development",
            "Begin applying protective organic sprays (like potassium bicarbonate or dilute milk sprays) early in the summer before symptoms appear",
            "Prune and destroy infected older leaves from the center of the plant to reduce spore loads without reducing yield"
        ],
        "severity": "Medium"
    },
    "Strawberry Leaf scorch": {
        "description": "Strawberry leaf scorch is a common foliar fungal disease caused by the pathogen Diplocarpon earlianum. The disease is most severe during cool, wet spring and autumn seasons. It starts as small, circular, dark purple spots on the upper leaf surfaces. As the lesions expand, they coalesce, causing large portions of the leaf to turn dark brown, dry out, and curl upward at the edges, giving the leaf a scorched, burnt appearance. Severely scorched leaves dry up and die, which stunts plant growth, reduces runner production, and decreases the size and sweetness of the strawberry harvest.",
        "supplements": "Apply Captan 50% WP (2.5g/L) or Myclobutanil (0.5ml/L) starting at new growth in spring and continue on a 10-14 day schedule. Supplement with foliar application of Zinc Sulfate (1.5g/L) and Potassium Sulfate (2g/L) to improve leaf recovery and vigor.",
        "prevention_steps": [
            "Plant certified disease-free strawberry runners and select resistant cultivars like Allstar or Honeoye",
            "Renovate strawberry beds annually by mowing old foliage after harvest and raking away all debris to reduce overwintering fungi",
            "Ensure plants are spaced 20-30cm apart in a well-drained, raised bed to facilitate rapid drying of leaves after rain",
            "Mulch the bed with clean pine straw or wheat straw to keep berries and leaves off the damp soil",
            "Avoid overhead irrigation; use drip tapes or hand-water at the soil level to prevent water from splashing spores"
        ],
        "severity": "Medium"
    },
    "Strawberry healthy": {
        "description": "Your strawberry leaf is exceptionally healthy, displaying a bright green color, clean serrated leaf margins, and zero evidence of leaf scorch, leaf spot, or grey mold. Healthy strawberry plants form beautiful white blossoms that develop into sweet, juicy red berries. Maintaining a clean garden bed, applying protective straw mulch, and keeping runner populations managed will keep your strawberry patch productive and thriving for years.",
        "supplements": "Apply a balanced fertilizer (10-10-10) at 450g per 10 square meters during bed renovation in summer. Supplement with foliar Calcium (3g/L) during early bloom to improve berry firmness and shelf life. Apply organic compost tea to boost soil health.",
        "prevention_steps": [
            "Renew strawberry beds every 2-3 years, replacing old, less productive mother plants with fresh, disease-free runners",
            "Apply a 5-8cm layer of clean straw mulch around the plants in spring to suppress weeds and keep soil from splashing on leaves",
            "Thin out excess runner plants during the growing season to prevent overcrowded, humid, disease-susceptible beds",
            "Keep the strawberry bed entirely free of weeds, which compete for light, water, and invite destructive insect pests",
            "Water early in the morning so that any water that gets on the leaves has ample time to dry completely in the sun"
        ],
        "severity": "None"
    },
    "Tomato Bacterial spot": {
        "description": "Tomato bacterial spot is a highly contagious, destructive disease caused by Xanthomonas vesicatoria. The pathogen affects all above-ground parts of the tomato plant, including leaves, stems, and fruit. It is highly favored by warm, wet, humid conditions and is easily spread by wind-blown rain, overhead watering, and physical handling. Symptoms appear as small, water-soaked, circular spots on leaves that turn dark brown or black and are often surrounded by yellow halos. Severely infected leaves turn yellow and drop off, exposing fruit to sunscald. On fruit, raised, dark, scab-like lesions appear, ruining the crop.",
        "supplements": "Apply Copper Hydroxide (2g/L) mixed with Mancozeb 80% WP (2.5g/L) in a protective tank-mix to combat bacterial cells. Alternatively, use Streptomycin Sulfate (bactericide at 1g/L) under severe pressure. Supplement with foliar Potassium Phosphite (3ml/L) to strengthen tissues.",
        "prevention_steps": [
            "Only purchase and plant certified disease-free seeds and premium-quality greenhouse tomato transplants",
            "Maintain a strict 2-3 year crop rotation sequence, avoiding planting tomatoes where peppers or eggplants grew recently",
            "Always water tomatoes at the base using drip irrigation or soaker hoses; keep foliage dry",
            "Prune the lower leaves of the tomato plants up to 30-45cm from the ground to prevent soil-borne bacteria from splashing up",
            "Sanitize all stakes, tomato cages, pruning shears, and garden tools with a disinfectant after working on plants"
        ],
        "severity": "Medium"
    },
    "Tomato Early blight": {
        "description": "Tomato early blight is a very common fungal disease caused by Alternaria solani. It typically targets the older, lower leaves of the tomato plant first. The infection causes dark brown, circular spots that grow larger and develop distinct concentric rings, resembling a 'bulls-eye' or 'target' pattern. Yellowing of leaf tissue surrounding the spots is common. Warm, humid weather with frequent dews or rainfall drives early blight spread. If left unchecked, the fungus climbs up the plant, causing leaves to dry up and drop off, weakening the plant and exposing the fruit to sunscald.",
        "supplements": "Apply Chlorothalonil 75% WP (2g/L) or Copper Oxychloride (2.5g/L) preventively every 7-10 days. For curative action, use Azoxystrobin (Headline/Quadris at 0.8ml/L) or Difenoconazole (0.6ml/L). Supplement with foliar Calcium Chloride (3g/L) to reduce susceptibility.",
        "prevention_steps": [
            "Rotate tomatoes with non-solanaceous crops such as corn, beans, or garlic for at least 2 years",
            "Apply a thick 5-8cm layer of organic mulch (clean straw, leaves, or plastic) around the base of plants to prevent soil splash",
            "Stake and trellis tomato plants off the ground and prune lower branches to improve air circulation and sunlight penetration",
            "Water early in the day at the base of the plant to ensure any wet foliage dries out quickly before evening",
            "Clean up and remove all tomato plant debris from the garden at the end of the season to prevent overwintering"
        ],
        "severity": "Medium"
    },
    "Tomato Late blight": {
        "description": "Tomato late blight is a highly destructive, fast-spreading disease caused by the oomycete pathogen Phytophthora infestans. Thriving in cool, damp, rainy weather, it can devastate healthy tomato patches in less than a week. It begins as large, water-soaked, dark grey-green patches on leaves that turn brown and paper-dry. In high humidity, a white, velvety, mold-like growth appears on the undersides of infected leaves. Stems develop dark brown to black greasy-looking lesions that cause branches to snap. Fruit develops large, firm, dark brown, leathery patches, rendering them completely inedible.",
        "supplements": "Apply Metalaxyl-M + Mancozeb (Ridomil Gold at 2.5g/L) or Cymoxanil (1.5g/L) immediately upon first symptoms. For preventive protection, use Chlorothalonil (2g/L) or Copper Hydroxide (2.5g/L). Supplement with systemic Potassium Phosphite (3ml/L) foliar spray.",
        "prevention_steps": [
            "Select and plant late-blight-resistant tomato varieties such as Defiant, Mountain Merit, or Plum Regal",
            "Scout tomato plants daily during periods of cool, wet, humid weather to catch infections at the absolute earliest stage",
            "Avoid planting tomatoes near potato fields, as late blight easily spreads back and forth between these two hosts",
            "Never compost late-blight-infected tomato plants; seal them in plastic bags and throw them in the trash to stop spore spread",
            "Maintain excellent canopy ventilation by keeping plants staked, caged, and properly pruned throughout the season"
        ],
        "severity": "Severe"
    },
    "Tomato Leaf Mold": {
        "description": "Tomato leaf mold is a fungal disease caused by Passalora fulva (previously Fulvia fulva). It is most common in greenhouse environments with high humidity and poor air circulation, but can also occur in wet outdoor gardens. The disease starts as pale green or yellow spots on the upper leaf surfaces. On the corresponding undersides of the leaves, a distinctive olive-green to purplish-brown, velvety layer of fungal spores develops. As the disease advances, leaves turn completely yellow, wither, and drop, which reduces fruit sizes and yields.",
        "supplements": "Apply Copper Hydroxide (2g/L) or Chlorothalonil (2.5g/L) at first sign of yellowing. For systemic control, use Carbendazim 50% WP (1g/L) or Difenoconazole (0.5ml/L). Supplement with foliar Potassium Sulfate (2g/L) to strengthen plant leaves.",
        "prevention_steps": [
            "Plant leaf-mold-resistant tomato cultivars, which are widely available for greenhouse production",
            "Reduce humidity levels below 85% in greenhouses by using ventilation fans, exhaust systems, and horizontal air flow fans",
            "Prune the lower leaves and sucker branches to ensure a highly open plant structure that lets air pass through freely",
            "Water plants using drip irrigation at the soil surface, avoiding any wetting of the tomato leaves",
            "Keep greenhouse structures thoroughly sanitized, washing all benches, walls, and pots between crop cycles"
        ],
        "severity": "Medium"
    },
    "Tomato Septoria leaf spot": {
        "description": "Septoria leaf spot is one of the most common foliar diseases affecting tomatoes, caused by the fungus Septoria lycopersici. The disease thrives in warm, humid weather. It typically starts on the oldest lower leaves, presenting as numerous tiny, circular spots with dark brown borders and pale grey or tan centers. Inside the grey centers, tiny black pimple-like structures (fruiting bodies) can be seen with a magnifying glass. Infected leaves rapidly turn yellow, dry up, and drop off, leading to severe defoliation that weakens the plant and exposes the tomatoes to sunscald.",
        "supplements": "Apply Chlorothalonil 75% WP (2g/L) or Copper Oxychloride (2.5g/L) preventively when lower leaves show first spots. For curative control, use Azoxystrobin (0.8ml/L) or Pyraclostrobin (0.6ml/L). Supplement with foliar Zinc Sulfate (1.5g/L) to assist recovery.",
        "prevention_steps": [
            "Enforce a 2-year crop rotation program, keeping tomatoes away from areas where potatoes or peppers grew",
            "Apply a thick organic straw or plastic mulch under the tomatoes to prevent soil-borne spores from splashing onto the leaves",
            "Stake and trellis tomato vines and prune off the bottom 30-45cm of leaves to create a barrier against soil splash",
            "Eradicate solanaceous weeds (like nightshade or horsenettle) around the garden, which serve as alternate hosts for the fungus",
            "Water early in the morning at the soil level; avoid overhead sprinklers to keep leaves dry and clean"
        ],
        "severity": "Medium"
    },
    "Tomato Spider mites Two-spotted spider mite": {
        "description": "The two-spotted spider mite (Tetranychus urticae) is a tiny arachnid pest that sucks plant juices from tomato leaves. Mite outbreaks are highly favored by hot, dry, dusty weather. Symptoms begin as tiny yellow or white speckles (stippling) on the upper surface of leaves. As mite populations grow, a fine, delicate silk webbing becomes visible on the leaf undersides and stems. Leaves eventually turn bronze, yellow, dry out, and drop off. Heavy mite feeding stunts plant growth, reduces yields, and can kill entire tomato plants.",
        "supplements": "Apply Abamectin (0.5ml/L) or Bifenazate (0.6ml/L) as a selective miticide to control heavy infestations. For organic control, use Neem Oil (5ml/L) or Insecticidal Soap (15ml/L). Supplement with foliar Potassium Silicate (2ml/L) to make leaves less palatable to mites.",
        "prevention_steps": [
            "Keep tomato plants well-watered and avoid drought stress, as thirsty, stressed plants are highly attractive to spider mites",
            "Regularly spray the undersides of tomato leaves with a sharp stream of water to physically wash away mites and destroy their webs",
            "Avoid using broad-spectrum chemical insecticides, which kill beneficial predatory insects that naturally control mite numbers",
            "Release commercially available predatory mites (such as Phytoseiulus persimilis) early in the season as a biological control",
            "Control dusty conditions around the garden, as dust encourages spider mite reproduction and interferes with predators"
        ],
        "severity": "Medium"
    },
    "Tomato Target Spot": {
        "description": "Tomato target spot is caused by the fungal pathogen Corynespora cassiicola. The disease flourishes in warm, highly humid climates and greenhouse environments. Symptoms appear as small, circular, water-soaked spots on leaves that turn brown and develop prominent concentric rings, resembling a target. These spots are often surrounded by yellow halos. Unlike early blight, target spot lesions can also develop directly on stems and fruit as dark, sunken, circular spots. Severe leaf infection leads to rapid defoliation, dramatically reducing tomato quality and marketable yield.",
        "supplements": "Apply Chlorothalonil 75% WP (2g/L) or Azoxystrobin (0.75ml/L) preventively when humidity is high. For curative control, use Boscalid or Pyraclostrobin (Headline at 0.6ml/L). Supplement with foliar Calcium Nitrate (3g/L) to strengthen plant stems.",
        "prevention_steps": [
            "Select tomato varieties that are less susceptible to target spot, and ensure wide spacing (at least 60-75cm) at planting",
            "Stake and trellis tomato plants to keep branches off the ground, and prune lower leaves to promote good canopy ventilation",
            "Use drip irrigation to water plants at the base, and avoid overhead watering that keeps leaf surfaces wet for hours",
            "Practice a strict crop rotation program, avoiding fields with a history of target spot on cotton, soybeans, or peppers",
            "Remove and destroy all infected plant residues after harvest to minimize the number of overwintering fungal spores"
        ],
        "severity": "Medium"
    },
    "Tomato Tomato Yellow Leaf Curl Virus": {
        "description": "Tomato Yellow Leaf Curl Virus (TYLCV) is a highly destructive viral disease transmitted by the sweetpotato whitefly (Bemisia tabaci). The virus causes severe stunting of tomato plants, especially if infected early. Leaves become very small, cup or curl tightly upward, turn bright yellow along the margins, and show interveinal chlorosis. Flowers typically drop off before setting fruit, leading to a complete loss of marketable tomatoes. Once a plant is infected with TYLCV, there is no cure, and it will remain a source of virus for whiteflies to transmit to healthy crops.",
        "supplements": "No cure exists for the virus. Apply systemic insecticides like Imidacloprid (0.5ml/L) or Acetamiprid (0.4g/L) to control the whitefly vector. Use foliar Zinc and Manganese sprays (2g/L) to help mildly affected plants sustain limited growth.",
        "prevention_steps": [
            "Plant TYLCV-resistant tomato cultivars, which are highly effective at preventing severe crop losses",
            "Apply a silver-colored or reflective plastic mulch around tomato beds to repel whiteflies and prevent them from landing on crops",
            "Install yellow sticky cards near plants to monitor whitefly populations and catch them before they multiply",
            "Inspect plants weekly and immediately pull up, bag, and destroy any tomatoes showing confirmed viral symptoms",
            "Keep the area around tomato beds free of weeds and volunteer crops that can act as hosts for both whiteflies and the virus"
        ],
        "severity": "Severe"
    },
    "Tomato Tomato mosaic virus": {
        "description": "Tomato Mosaic Virus (ToMV) is an extremely stable, highly infectious virus that can cause significant damage to tomatoes. It is primarily spread mechanically through the hands of gardeners, contaminated pruning tools, stakes, and infected seeds. The disease produces a striking mosaic pattern of alternating light green and dark green patches on leaves. Leaves may become highly distorted, blistered, elongated, or take on a narrow 'fern-like' appearance. Infected tomato plants are stunted, produce fewer flowers, and the fruit shows internal browning and uneven ripening.",
        "supplements": "No chemical cure is available for viral infections. Apply systemic bio-stimulants containing seawood extract (3ml/L) and balanced liquid nutrients to support plant stamina. Spray tools with a disinfectant between uses.",
        "prevention_steps": [
            "Always purchase certified virus-free tomato seeds and transplants from highly reputable seed companies",
            "Wash hands thoroughly with soap and warm water, or dip tools in a 20% dry milk or 10% bleach solution before handling plants",
            "Avoid smoking or using tobacco products near tomato plants, as tobacco can carry related mosaic viruses that spread via touch",
            "Promptly remove, bag, and destroy any tomato plants showing mosaic symptoms—do not touch healthy plants afterward",
            "Sterilize all stakes, cages, and gardening equipment with a disinfectant solution at the end of the growing season"
        ],
        "severity": "High"
    },
    "Tomato healthy": {
        "description": "Your tomato leaf is in perfect health! It exhibits a rich, uniform green color, excellent turgor pressure, and no signs of fungal spots, bacterial lesions, or viral mottling. Healthy tomato plants are vigorous climbers that produce high quantities of fragrant, delicious red fruit. Maintaining a regular watering schedule, staking the plants properly, and scouting for pests regularly will ensure your tomato crop remains in this exceptional, high-yielding condition.",
        "supplements": "Apply a tomato-specific NPK fertilizer (5-10-10 or 8-24-24) at 50g per plant when the first fruit cluster sets. Supplement with Calcium Nitrate (3g/L) weekly to prevent blossom-end rot. Use Epsom Salt (Magnesium Sulfate at 2g/L) foliar spray.",
        "prevention_steps": [
            "Provide sturdy stakes, cages, or trellises to support tomato vines, keeping leaves and developing fruit off the damp soil",
            "Prune suckers and lower branches up to 30cm from the ground to improve air movement and reduce soil splash",
            "Apply a clean straw or grass clip mulch to regulate soil moisture, suppress weeds, and prevent soil splash",
            "Water deeply at the base of the plant once or twice a week, allowing the top inch of soil to dry slightly between waterings",
            "Scout plants twice weekly, checking the undersides of leaves for hornworms, whiteflies, or early signs of leaf spots"
        ],
        "severity": "None"
    },
}


# ─── Camera Predict API ────────────────────────────────────────────────────────
# ─── Dynamic Image Details Customization Helper ─────────────────────────────────
def _customize_info_for_image(info, plant, disease, confidence, image_url):
    import copy
    import hashlib
    
    info = copy.deepcopy(info)
    
    # Generate a unique seed based on the image URL to make sure every single image's text differs
    image_hash = hashlib.md5(image_url.encode('utf-8')).hexdigest()
    hash_num = int(image_hash[:6], 16)
    
    # 1. Customize Description with dynamic model details and localized text
    confidence_phrases = [
        f"The AI neural scanner has parsed this leaf specimen and discovered patterns of {disease} affecting {plant} tissues, registering a clear {confidence}% diagnostic match.",
        f"Deep learning features identify a {confidence}% characteristic match for {disease} on this {plant} crop specimen.",
        f"A robust {confidence}% neural network alignment suggests early indicators of {disease} on the photographed {plant} foliage.",
        f"With {confidence}% prediction confidence, the diagnostic engine flags signature markers matching {disease} on this {plant} leaf image."
    ]
    selected_phrase = confidence_phrases[hash_num % len(confidence_phrases)]
    
    soil_water_variations = [
        "We recommend optimizing crop hydration and monitoring close leaf sectors to prevent any lateral pathogen spread.",
        "Ensure local soil drainage is pristine and remove any weed competitors within a 2-meter canopy radius.",
        "A regular nitrogen-potassium balance inspection is advised to keep the crop's natural immunity elevated.",
        "Isolate heavily spotted branches to maintain general greenhouse/field hygiene."
    ]
    selected_remark = soil_water_variations[(hash_num >> 2) % len(soil_water_variations)]
    
    orig_desc = info.get("description", "")
    info["description"] = f"{orig_desc} {selected_phrase} {selected_remark}"
    
    # 2. Customize Supplements
    dosage_levels = ["mild prophylactic", "standard curative", "intensive recovery"]
    dosage_selected = dosage_levels[hash_num % len(dosage_levels)]
    
    timing_options = [
        f"Apply these supplement formulations as a {dosage_selected} spray during cool evening hours to optimize absorption.",
        f"A {dosage_selected} treatment frequency should be maintained, ideally applying under dry foliar conditions.",
        f"Pair the listed mineral supplements with a humic-acid soil drench for accelerated root growth.",
        f"Verify foliage response within 6 days post-application to adjust the supplement concentration if needed."
    ]
    selected_supp_remark = timing_options[(hash_num >> 4) % len(timing_options)]
    
    orig_supp = info.get("supplements", "")
    info["supplements"] = f"{orig_supp} {selected_supp_remark}"
    
    # 3. Customize and dynamically vary/shuffle Prevention Steps
    steps = info.get("prevention_steps", [])
    if isinstance(steps, list) and len(steps) > 0:
        steps_copy = list(steps)
        extra_prevention = [
            f"Thoroughly clean and sanitize all harvesting equipment used on these {plant} rows to stop mechanical vectors.",
            f"Incorporate a 3-meter safety buffer zone around the scanned crop to inspect for active insect vectors.",
            f"Record this specific scan timestamp (Ref: {image_hash[:8]}) inside your crop health tracking journal.",
            f"Provide slight afternoon shading if leaf scorch signs or environmental stress symptoms intensify."
        ]
        inserted_step = extra_prevention[(hash_num >> 6) % len(extra_prevention)]
        
        # Swapping one default step with our unique custom step
        if len(steps_copy) >= 3:
            steps_copy[len(steps_copy) - 1] = inserted_step
        else:
            steps_copy.append(inserted_step)
            
        # Swap two elements to make the list order unique per image
        if len(steps_copy) >= 4:
            idx1 = hash_num % len(steps_copy)
            idx2 = (hash_num + 3) % len(steps_copy)
            steps_copy[idx1], steps_copy[idx2] = steps_copy[idx2], steps_copy[idx1]
            
        info["prevention_steps"] = steps_copy
        
    return info


# ─── Camera Predict API ────────────────────────────────────────────────────────
@login_required(login_url='login')
def camera_predict(request):
    """
    Accepts a base64-encoded image from the camera (POST JSON),
    saves it to a temp file, runs prediction, returns JSON result.
    Now validates that the image is actually a crop leaf.
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)

    try:
        data = json.loads(request.body)
        image_data = data.get('image', '')

        if ',' in image_data:
            image_data = image_data.split(',')[1]

        image_bytes = base64.b64decode(image_data)

        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            tmp.write(image_bytes)
            tmp_path = tmp.name

        fs = FileSystemStorage()
        filename = f"camera_{uuid.uuid4().hex}.jpg"
        with open(tmp_path, 'rb') as f:
            saved_name = fs.save(filename, f)
        image_url = fs.url(saved_name)
        image_path = fs.path(saved_name)
        os.unlink(tmp_path)

        plant, disease, confidence, is_crop = predict_disease(image_path)

        # ── Crop validation check ─────────────────────────────────────────
        if not is_crop:
            return JsonResponse({
                'success': False,
                'is_crop': False,
                'error': 'not_a_crop',
                'message': '🌿 This does not appear to be a crop leaf image. Please take a clear photo of a crop leaf only.',
                'confidence': confidence,
                'image_url': image_url,
            })

        is_healthy = 'healthy' in disease.lower()
        key = f"{plant} {disease}"
        info = DISEASE_INFO.get(key, {
            "description": f"Detailed diagnostic information is currently being processed for {plant} {disease}.",
            "supplements": "General balanced NPK fertilization and micronutrient spray recommended.",
            "prevention_steps": [
                "Monitor crops daily for early signs of pathogen or pest infestation",
                "Ensure proper crop spacing and ventilation to reduce leaf moisture",
                "Use drip irrigation instead of overhead watering to keep foliage dry"
            ],
            "severity": "Unknown"
        })

        # Apply dynamic variation to make every single image result unique
        info = _customize_info_for_image(info, plant, disease, confidence, image_url)

        # Save to database
        CropPrediction.objects.create(
            user=request.user if request.user.is_authenticated else None,
            image=saved_name,
            plant=plant,
            disease=disease,
            confidence=confidence
        )

        return JsonResponse({
            'success': True,
            'is_crop': True,
            'plant': plant,
            'disease': disease,
            'confidence': confidence,
            'is_healthy': is_healthy,
            'image_url': image_url,
            'info': info,
        })

    except Exception as e:
        import traceback
        print(traceback.format_exc())
        return JsonResponse({'error': str(e)}, status=500)


# ─── Main Home View ────────────────────────────────────────────────────────────
@login_required(login_url='login')
def home(request):
    context = {}
    if request.method == 'POST' and request.FILES.get('image'):
        try:
            image = request.FILES['image']
            fs = FileSystemStorage()
            filename = fs.save(image.name, image)
            image_url = fs.url(filename)
            image_path = fs.path(filename)

            plant, disease, confidence, is_crop = predict_disease(image_path)

            if not is_crop:
                context = {
                    'error': '🌿 This image does not appear to be a crop leaf. Please upload a clear photo of a crop leaf for accurate disease detection.',
                    'prediction_error': True
                }
            else:
                is_healthy = 'healthy' in disease.lower()
                key = f"{plant} {disease}"
                info = DISEASE_INFO.get(key, {
                    "description": f"Detailed diagnostic information is currently being processed for {plant} {disease}.",
                    "supplements": "General balanced NPK fertilization and micronutrient spray recommended.",
                    "prevention_steps": [
                        "Monitor crops daily for early signs of pathogen or pest infestation",
                        "Ensure proper crop spacing and ventilation to reduce leaf moisture",
                        "Use drip irrigation instead of overhead watering to keep foliage dry"
                    ],
                    "severity": "Unknown"
                })

                # Apply dynamic variation to make every single image result unique
                info = _customize_info_for_image(info, plant, disease, confidence, image_url)

                # Save the prediction to the database
                CropPrediction.objects.create(
                    user=request.user,
                    image=filename,
                    plant=plant,
                    disease=disease,
                    confidence=confidence
                )

                context = {
                    'image_url': image_url,
                    'plant': plant,
                    'disease': disease,
                    'confidence': confidence,
                    'is_healthy': is_healthy,
                    'info': info,
                }
        except Exception as e:
            import traceback
            print(f"Prediction Error: {str(e)}")
            print(traceback.format_exc())
            context = {
                'error': f'System Error: {str(e)}. Please ensure your internet connection is stable for the initial model download.',
                'prediction_error': True
            }

    # Fetch user's previous predictions for history dashboard
    history = CropPrediction.objects.filter(user=request.user).order_by('-created_at')[:10]
    context['history'] = history
    return render(request, 'prediction/home.html', context)


def signup_view(request):
    if request.user.is_authenticated:
        return redirect('home')
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, "Registration successful.")
            return redirect('home')
        else:
            messages.error(request, "Unsuccessful registration. Invalid information.")
    else:
        form = UserCreationForm()
    return render(request, 'prediction/signup.html', {'form': form})


def login_view(request):
    if request.user.is_authenticated:
        return redirect('home')
    if request.method == 'POST':
        form = AuthenticationForm(request, data=request.POST)
        if form.is_valid():
            username = form.cleaned_data.get('username')
            password = form.cleaned_data.get('password')
            user = authenticate(username=username, password=password)
            if user is not None:
                login(request, user)
                messages.info(request, f"You are now logged in as {username}.")
                return redirect('home')
            else:
                messages.error(request, "Invalid username or password.")
        else:
            messages.error(request, "Invalid username or password.")
    else:
        form = AuthenticationForm()
    return render(request, 'prediction/login.html', {'form': form})


def logout_view(request):
    logout(request)
    messages.info(request, "You have successfully logged out.")
    return redirect('login')


@login_required(login_url='login')
def about(request):
    return render(request, 'prediction/about.html')


@login_required(login_url='login')
def how_it_works(request):
    return render(request, 'prediction/how_it_works.html')


@login_required(login_url='login')
def contact(request):
    if request.method == 'POST':
        name = request.POST.get('name')
        email = request.POST.get('email')
        phone = request.POST.get('phone', '')
        message = request.POST.get('message')
        
        if name and email and message:
            from .models import ContactMessage
            ContactMessage.objects.create(name=name, email=email, phone=phone, message=message)
            messages.success(request, 'Your message has been sent successfully!')
            return redirect('contact')
            
    return render(request, 'prediction/contact.html')


@login_required(login_url='login')
def disease(request):
    return render(request, 'prediction/disease.html')

# @login_required(login_url='login')
# @csrf_exempt
# def chat_answer(request):
#     if request.method == "POST":
#         try:
#             data = json.loads(request.body)
#             question = data.get('question', '')
#         except Exception:
#             return JsonResponse({'error': 'Invalid JSON'}, status=400)
#         # Configure Gemini client
#         genai.configure(api_key=settings.GEMINI_API_KEY)
#         model = genai.GenerativeModel('gemini-1.5-flash')
#         # Generate response from Gemini
#         response = model.generate_content(question)
#         answer = response.text if hasattr(response, 'text') else str(response)
#         # Save chat message linked to user
#         if request.user.is_authenticated:
#             ChatMessage.objects.create(user=request.user, user_message=question, bot_response=answer)
#         return JsonResponse({'response': answer})
#     return JsonResponse({'error': 'POST required'}, status=400)
# @login_required(login_url='login')
# @csrf_exempt
# def chat_answer(request):
#     if request.method == "POST":
#         try:
#             data = json.loads(request.body)
#             question = data.get('question', '')
#         except Exception:
#             return JsonResponse({'error': 'Invalid JSON'}, status=400)
#         try:
#             import google.genai as genai_new
#             client = genai_new.Client(api_key=settings.GEMINI_API_KEY)
#             response = client.models.generate_content(
#                 model='gemini-2.0-flash',
#                 contents=question
#             )
#             answer = response.text
#         except Exception as e:
#             return JsonResponse({'response': f'Error: {str(e)}'})
#         if request.user.is_authenticated:
#             ChatMessage.objects.create(user=request.user, user_message=question, bot_response=answer)
#         return JsonResponse({'response': answer})
#     return JsonResponse({'error': 'POST required'}, status=400)
@login_required(login_url='login')
@csrf_exempt
def chat_answer(request):
    if request.method == "POST":
        try:
            data = json.loads(request.body)
            question = data.get('question', '')
        except Exception:
            return JsonResponse({'error': 'Invalid JSON'}, status=400)
        try:
            from groq import Groq
            client = Groq(api_key=settings.GROQ_API_KEY)
            prompt = f"""You are CropAI, an expert agricultural assistant specializing in crop diseases, plant health, and farming advice for Pakistani farmers.
Answer questions about crop diseases, symptoms, treatments, prevention, and general farming tips.
Be concise, friendly, and helpful. Reply in the same language the user writes in (Urdu or English).

User question: {question}"""
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}]
            )
            answer = response.choices[0].message.content
        except Exception as e:
            return JsonResponse({'response': f'Error: {str(e)}'})
        if request.user.is_authenticated:
            ChatMessage.objects.create(user=request.user, user_message=question, bot_response=answer)
        return JsonResponse({'response': answer})
    return JsonResponse({'error': 'POST required'}, status=400)
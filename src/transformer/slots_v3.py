"""Shared preprocessing for training and inference. No passenger answers are stored here."""
import re
import unicodedata
from dataclasses import dataclass

FIELDS = ('ECON_COUNT', 'ECON_WEIGHT', 'BIZ_COUNT', 'BIZ_WEIGHT', 'DIMENSIONS')
GENERIC = tuple('VALUE_' + chr(65 + i // 26) + chr(65 + i % 26) for i in range(64))
SLOTS = tuple('[' + x + ']' for x in FIELDS + GENERIC)
MARKER = re.compile(r'\[(?:ECON_COUNT|ECON_WEIGHT|BIZ_COUNT|BIZ_WEIGHT|DIMENSIONS|VALUE_[A-Z]{2})\]')
# Whole IDs, times, decimal values, and synthetic Wi-Fi names. Do not split IDs into digits.
VALUE = re.compile('(?<![A-Za-z0-9])(?:(?:[A-Za-z]+-?\\d+[A-Za-z]*|[A-Z][a-z]+[A-Z][A-Za-z]+)(?![A-Za-z0-9])|\\d+(?::\\d+|[.,]\\d+)?(?:(?![A-Za-z0-9])|(?=(?i:kg|cm|lbs?|mm|tnd|eur|usd)\\b)))')
RESERVED = re.compile(r'\[(?:ECON_COUNT|ECON_WEIGHT|BIZ_COUNT|BIZ_WEIGHT|DIMENSIONS|VALUE_[A-Z]{2})\]')

def normalize(s):
    return unicodedata.normalize('NFKC', s)

def key(s):
    return s.casefold().replace(',', '.')

def clean(s):
    # Never allow user-provided placeholders to be interpreted as internal references.
    return RESERVED.sub('[literal reference]', normalize(s))

def cabin_fields(context):
    """Recognize the two-class cabin formats used by our documents and adaptation corpus.
    Fail closed for conflicting rows. Never infer missing numbers or weight basis.
    """
    aliases = {'ECON': r'economy(?: class)?|(?:classe )?[ée]conomie|(?:classe )?[ée]conomique',
               'BIZ': r'business(?: class)?|(?:classe )?affaires'}
    out = {}
    basis = 'unspecified'
    for prefix, alias in aliases.items():
        # Markdown row; bullet; or prose sentence. Match actual count and weight columns.
        patterns = [
            rf'(?im)^\s*\|\s*(?:{alias})\s*\|\s*(\d+)\s*[^|\n]*\|\s*([^|\n]+)\|',
            rf'(?im)^\s*-\s*(?:{alias})\s*:\s*(\d+)\s*[^,\n]*,\s*([^\n]+)',
            rf'(?i)(?:{alias})\s+passengers\s+may carry\s+(\d+)\s+cabin bags?\s+(weighing up to [^\n.]+|with a combined maximum weight of [^\n.]+)',
            rf'(?i)(?:passengers in\s+|en\s+)?(?:{alias})(?:\s+passengers)?(?:\s+may bring\s+|\s*,\s*)(\d+)\s*[^;,.\n]*[;,]\s*(?:maximum weight|poids maximum)\s*:\s*([^\.\n]+)',
        ]
        matches = [m for p in patterns for m in re.finditer(p, context)]
        if not matches:
            return None
        parsed = set()
        for m in matches:
            weight = re.search(r'\b(\d+(?:[.,]\d+)?)\s*kg\b', m[2], re.I)
            detail = m[2].casefold()
            b = ('total' if any(t in detail for t in ('overall', 'total', 'combined')) else
                 'per piece' if any(t in detail for t in ('per piece', 'par pièce', 'par piece')) else 'unspecified')
            parsed.add((m[1], weight[1] if weight else None, b))
        if len(parsed) != 1:
            return None
        count, weight, b = parsed.pop()
        out[prefix+'_COUNT'] = count
        out[prefix+'_WEIGHT'] = weight
        if prefix == 'BIZ':
            basis = b
    dims = set()
    for sentence in re.split(r'[\n.!?]', context):
        # Only explicit cabin dimension sentences; exclude checked baggage dimensions.
        low = sentence.casefold()
        if ('length' in low and 'width' in low and 'height' in low) or ('longueur' in low and 'largeur' in low and 'hauteur' in low):
            dims.update(re.findall(r'\b(\d+)\s*cm\b', sentence, re.I))
    if len(dims) > 1:
        return None
    out['DIMENSIONS'] = next(iter(dims), None)
    return out, basis

def cabin_intent(question):
    q = normalize(question).casefold()
    def has(*terms): return any(t in q for t in terms)
    if has('قياس','طول','ارتفاع','dimension','mesure'):
        return 'dimensions'
    if has('عدد','قداش من فاليز','قداش من قطعة','nombre','9addech men','how many'):
        return 'count'
    biz = has('business','بيزنس','رجال الأعمال','affaires')
    eco = has('econom','économ','إيكونومي','ايكونومي','اقتصادي')
    if biz and has('بالقطعة','بالمجموع','لكل فاليزة','للفاليزات الكل','محسوب كيفاش','par pièce','par valise','per piece'):
        return 'per_piece'
    if has('وزن','كيلو','kilo','poids','weight','kg'):
        if biz and not eco: return 'weight_business'
        if eco and not biz: return 'weight_economy'
        return 'weight_general'
    return None

REQUESTS = {'weight_economy': ('ECON_WEIGHT',), 'weight_business': ('BIZ_WEIGHT',),
            'per_piece': ('BIZ_WEIGHT',), 'weight_general': ('ECON_WEIGHT','BIZ_WEIGHT'),
            'count': ('ECON_COUNT','BIZ_COUNT'), 'dimensions': ('DIMENSIONS',)}

@dataclass
class Prepared:
    question: str
    context: str
    mapping: dict
    required: tuple | None = None
    intent: str | None = None
    basis: str | None = None

    def target(self, answer):
        answer = clean(answer)
        if self.required is not None:
            expected = iter(self.required)
            def sub(m):
                slot = next(expected, None)
                if slot is None or key(self.mapping[slot]) != key(m[0]):
                    raise ValueError('Target does not match requested field order')
                return slot
            text = VALUE.sub(sub, answer)
            if next(expected, None) is not None:
                raise ValueError('Missing target field')
            return text
        lookup = {key(v): k for k,v in self.mapping.items()}
        def sub(m):
            if key(m[0]) not in lookup:
                raise ValueError('Target value absent from context: '+m[0])
            return lookup[key(m[0])]
        return VALUE.sub(sub, answer)

    def restore(self, generated):
        markers = MARKER.findall(generated)
        if any(m not in self.mapping for m in markers):
            raise ValueError('Unknown or absent reference')
        if self.required is not None and tuple(markers) != self.required:
            raise ValueError('Missing, extra or misordered requested fields')
        remainder = MARKER.sub('', generated)
        if any(c.isdecimal() for c in remainder) or '[' in remainder or ']' in remainder:
            raise ValueError('Unbound numeric value or malformed reference')
        if not remainder.strip() or not re.search(r'[\u0600-\u06ff]', remainder):
            raise ValueError('No Derja response')
        # Require vocabulary consistent with the requested attribute. This is a
        # conservative heuristic, not a complete semantic verifier.
        if self.required is not None:
            if self.intent == 'dimensions' and not any(x in remainder for x in ('قياس','طول','ارتفاع','صنتيمتر')):
                raise ValueError('Dimension wording missing')
            if self.intent == 'count' and not any(x in remainder for x in ('قطعة','فاليز','باقاج')):
                raise ValueError('Count wording missing')
            if self.intent.startswith('weight') or self.intent == 'per_piece':
                if not any(x in remainder for x in ('وزن','كيلو')):
                    raise ValueError('Weight wording missing')
        # Additional conservative checks for the two business weight meanings.
        if self.intent in ('weight_business','weight_general','per_piece') and '[BIZ_WEIGHT]' in markers:
            if self.basis == 'total' and 'بالمجموع' not in remainder:
                raise ValueError('Total weight wording missing')
            if self.basis == 'per piece' and not any(x in remainder for x in ('لكل فاليزة','لكل قطعة','للفاليزة الواحدة')):
                raise ValueError('Per-piece wording missing')
        return MARKER.sub(lambda m: self.mapping[m[0]], generated).strip()

def prepare(question, context):
    question, context = clean(question), clean(context)
    intent = cabin_intent(question)
    cabin = cabin_fields(context) if intent else None
    # Restrict semantic normalization to actual cabin policies, not arbitrary two-class tables.
    if cabin and any(t in context.casefold() for t in ('hand baggage','bagages à main','bagages cabine','cabin baggage','cabin bag','bagage(s) à main')):
        values,basis = cabin
        mapping = {'['+k+']': v for k,v in values.items() if v is not None}
        required = tuple('['+k+']' for k in REQUESTS[intent] if values[k] is not None)
        lines = ['Cabin baggage policy.']
        for field in FIELDS:
            lines.append(field.replace('_',' ').lower()+': '+('['+field+']' if values[field] is not None else 'not specified'))
        lines += ['Business weight basis: '+basis, 'Requested information: '+intent.replace('_',' ')]
        return Prepared(question, '\n'.join(lines), mapping, required, intent, basis)
    mapping = {}
    lookup = {}
    def bind(m):
        v=m[0]; k=key(v)
        if k not in lookup:
            if len(mapping) >= len(GENERIC): raise ValueError('Too many distinct context values')
            slot='['+GENERIC[len(mapping)]+']'; mapping[slot]=v;lookup[k]=slot
        return lookup[k]
    masked = VALUE.sub(bind, context)
    masked_q = VALUE.sub(lambda m: lookup.get(key(m[0]), m[0]), question)
    return Prepared(masked_q, masked, mapping)

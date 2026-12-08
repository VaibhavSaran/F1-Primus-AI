"""Public publisher identities shared by chat citations and dataset exports."""
import re
from urllib.parse import urlsplit

OFFICIAL_DOMAINS = ('formula1.com', 'fia.com', 'pirelli.com', 'mclaren.com', 'ferrari.com',
    'mercedesamgf1.com', 'redbullracing.com', 'williamsf1.com', 'astonmartinf1.com',
    'alpinef1.com', 'haasf1team.com', 'audi.com')
MEDIA_DOMAINS = ('autosport.com', 'motorsport.com', 'the-race.com', 'racefans.net', 'skysports.com')
DOMAINS = OFFICIAL_DOMAINS + MEDIA_DOMAINS
SEARCH_DOMAINS = OFFICIAL_DOMAINS + tuple('www.'+d for d in MEDIA_DOMAINS)


def publisher_host(host):
    return (host.split('.')[0] not in {'forum', 'forums', 'community'}
        and any(host == d or host.endswith('.'+d) for d in DOMAINS))


def citation_url(value):
    """Allow public publisher links, excluding credentials, query strings and fragments."""
    try:
        url = urlsplit(str(value or ''))
        host = url.hostname or ''
        if (url.scheme == 'https' and url.port in (None, 443)
                and not re.search(r'[\s<>"\x27\\]', str(value))
                and not url.username and not url.password and not url.query and not url.fragment
                and publisher_host(host)):
            return url.geturl()[:1200]
    except ValueError:
        pass
    return None

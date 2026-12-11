def eligible_roots(source):
    return {name:r for name,r in source['roots'].items() if 'success' not in r['events']}

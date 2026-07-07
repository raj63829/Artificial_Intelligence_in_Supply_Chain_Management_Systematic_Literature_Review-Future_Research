from django import template

register = template.Library()

@register.filter(name='zip')
def zip_lists(a, b):
    return zip(a, b)

@register.filter(name='split')
def split_string(value, key):
    return value.split(key)

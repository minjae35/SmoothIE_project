from extract import *
cases={'9011-07','9022-03','9035-11','9044-11'}
def make():
    im=Image.new('RGB',(4*224,4*260),'white')
    dr=ImageDraw.Draw(im)
    for j,e in enumerate(e for e in json.loads((OUT/'events.json').read_text()) if e['id'] in cases):
        for i,(label,key) in enumerate([('mid at 60 Hz','mid60'),('before at 30 Hz','pre'),('mid at 30 Hz','mid'),('after at 30 Hz','post')]):
            dr.text((i*224+3,j*260+2),f"{e['id']}  {label}\n{e['frames'][key]/60:.2f} s   {' / '.join(e['parts'])}",fill='black')
            im.paste(tile(e,1,key),(i*224,j*260+31))
    im.save(OUT/'clock_comparison.jpg',quality=95)
if __name__=='__main__':
    make()

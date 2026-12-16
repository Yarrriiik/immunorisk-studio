"""Локальный запуск собранной студии. Дополнительная оболочка для учебной копии."""
import socket, sys, threading, time, urllib.request, webbrowser
import run_web

def open_page(url):
    for attempt in range(120):
        try:
            with urllib.request.urlopen(url+'api/v1/health', timeout=1) as r:
                if r.status == 200:
                    webbrowser.open(url)
                    return
        except OSError:
            time.sleep(.5)

if __name__ == '__main__':
    check = '--no-browser' in sys.argv
    for port in range(8767,8778):
        try:
            with socket.socket() as test:
                test.bind(('127.0.0.1',port))
            break
        except OSError:
            continue
    else:
        sys.exit('Порты 8767-8777 заняты. Закройте другие экземпляры студии.')
    url = f'http://127.0.0.1:{port}/'
    print('Адрес студии:',url,'  Для остановки нажмите Ctrl+C.',flush=True)
    if not check:
        threading.Thread(target=open_page,args=(url,),daemon=True).start()
    sys.argv = ['run_web.py','--port',str(port)]
    run_web.main()

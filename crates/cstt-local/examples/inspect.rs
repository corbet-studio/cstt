use ort::session::Session;
fn main() {
    let env = ort::environment::init()
        .with_name("inspect")
        .build()
        .unwrap();
    for p in std::env::args().skip(1) {
        match Session::builder(&env).unwrap().commit_from_file(&p) {
            Ok(s) => {
                println!("== {p}");
                for i in s.inputs() {
                    println!("  in  {} {:?}", i.name(), i.dtype());
                }
                for o in s.outputs() {
                    println!("  out {} {:?}", o.name(), o.dtype());
                }
            }
            Err(e) => println!("== {p}: ERROR {e}"),
        }
    }
}

const form = $("#form"), f = form.elements;
let cars, turn = 0;
const current = () => cars[f.make.value].find(m => m.model === f.model.value);
const options = (list, chosen, name = v => v) => list.map(v => `<option value="${v}"${v === chosen ? " selected" : ""}>${name(v)}</option>`).join("");

// A new model brings its own usual power, years, fuels and gearbox.
function fit() {
  const car = current(), year = +f.year.value;
  f.fuel.innerHTML = options(car.fuels, car.fuels.includes(f.fuel.value) ? f.fuel.value : car.fuels[0], v => t("fuel_" + v));
  const gears = car.automatic > .98 ? ["1"] : car.automatic < .02 ? ["0"] : ["0", "1"];
  f.automatic.innerHTML = options(gears, gears.includes(f.automatic.value) ? f.automatic.value : gears[car.automatic > .5 ? gears.length - 1 : 0], v => t("gear_" + v));
  f.year.min = car.years[0]; f.year.max = car.years[1]; f.year.value = Math.min(Math.max(year, car.years[0]), car.years[1]);
}
function powerOf() { const car = current(); f.power.min = car.powers[0]; f.power.max = car.powers[1]; f.power.value = car.power; }

async function update() {
  const mine = ++turn, [year, miles, power] = $$("output", form);
  year.textContent = f.year.value; miles.textContent = num(+f.miles.value); power.textContent = `${f.power.value} ${t("hp")}`;
  const r = await api("api/predict", { make: f.make.value, model: f.model.value, year: +f.year.value, miles: +f.miles.value, power: +f.power.value, automatic: f.automatic.value === "1", fuel: f.fuel.value });
  if (mine !== turn) return;
  const pounds = v => "£" + num(Math.round(v / (v < 3000 ? 10 : 50)) * (v < 3000 ? 10 : 50));
  $("#plate").textContent = pounds(r.price); $("#range").textContent = t("range", { low: pounds(r.low), high: pounds(r.high) });
}

form.oninput = e => {
  if (e.target === f.make) f.model.innerHTML = options(cars[f.make.value].map(m => m.model));
  if (e.target === f.make || e.target === f.model) { fit(); powerOf(); }
  update();
};
form.onsubmit = e => e.preventDefault();
start(async () => {
  if (!cars) {
    cars = await api("api/cars");
    f.make.innerHTML = options(Object.keys(cars), "Volkswagen"); f.model.innerHTML = options(cars.Volkswagen.map(m => m.model), "Golf");
    fit(); powerOf();
  }
  fit(); update();
});
